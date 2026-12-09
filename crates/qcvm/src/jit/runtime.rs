//! The Rust side of compiled code: calls between functions, and the helpers that generated code
//! calls for anything that isn't plain arithmetic or memory access.
//!
//! Wherever possible, helpers call the same code as the interpreter (see `crate::host` and the
//! free functions in `crate::ops`), so that both backends behave the same by construction.
//!
//! Every helper is `extern "C"` and catches panics, as unwinding into generated code is undefined
//! behaviour. Helpers that can fail return a [`status`], and store the error (or panic) in the
//! [`JitCtx`] for generated code to pass on.

use std::{
    any::Any,
    cell::{Cell, RefCell},
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};

use anyhow::Context as _;
use glam::Vec3;

use super::{
    JitProgram,
    abi::{Slot, tag},
    state::Inner,
};
use crate::{
    ANONYMOUS_FUNCTION_NAME, CallSite, Compat, MAX_CALL_DEPTH, QcMemory, QcString, RETURN_ADDRS,
    RawArgs, Value, access_cache, function_args, host,
    load::Progs,
    ops::{self, VmMemory},
    progs::{
        EntityField, EntityRef, FieldPtr, StringRef, VmFunctionRef, VmScalar, VmValue,
        functions::{ArgSize, QcFunctionRef},
    },
    scalar_to_value,
    userdata::{ErasedContext, ErasedFunction, FnCall, Reentry},
};

/// The signature of a compiled QuakeC function. `frame` is the function's locals (initialised,
/// with its arguments copied in), and its 3 return words are written to `ret`.
pub(crate) type NativeFn =
    unsafe extern "C" fn(ctx: *const JitCtx<'static>, frame: *mut Slot, ret: *mut Slot) -> u32;

/// What helpers (and compiled functions) return.
pub(crate) mod status {
    /// Success.
    pub const OK: u32 = 0;
    /// Failure: the error (or panic) is stored in the `JitCtx`.
    pub const ERROR: u32 = 1;
    /// For host vector accesses: the host doesn't provide a vector there, so each component
    /// should be accessed separately.
    pub const UNHANDLED: u32 = 2;
}

/// Errors that generated code raises itself, see [`rt_fail`].
pub(crate) mod fail {
    /// A negative address. The argument is the address.
    pub const NEGATIVE_ADDRESS: u32 = 0;
    /// An address past the end of the globals. The argument is the address.
    pub const GLOBAL_OUT_OF_RANGE: u32 = 1;
    /// Control left the function's statements.
    pub const OUT_OF_BOUNDS: u32 = 2;
    /// A jump with an offset of 0.
    pub const ZERO_JUMP: u32 = 3;
    /// A fixed message. The argument indexes [`MESSAGES`].
    pub const MESSAGE: u32 = 4;

    /// The messages for [`MESSAGE`], as the interpreter words them.
    pub const MESSAGES: &[&str] = &[
        "Nonzero arg3 to STORE_V",
        "Nonzero arg2 to NOT_V",
        "Nonzero arg2 to NOT_S",
        "Nonzero arg2 to NOT_F",
        "Nonzero arg2 to NOT_FNC",
        "Nonzero arg2 to NOT_ENT",
        "storep_f: nonzero arg3",
    ];
}

/// How [`rt_truth`] tests a value.
pub(crate) mod truth {
    /// `VmScalar::is_null`, as `IF` and `IFNOT` test.
    pub const IS_NULL: u32 = 0;
    /// `VmScalar::is_false`, as `NOT_*`, `AND` and `OR` test.
    pub const IS_FALSE: u32 = 1;
}

/// A compiled function, by its index in the function table.
#[derive(Debug)]
pub(crate) struct CodeFn {
    /// The compiled code, or `None` for builtins.
    pub code: Option<NativeFn>,
    /// The addresses stored in the function's frame (see `QcFunctionRef::frame_range`).
    pub frame: Range<usize>,
}

/// A failure inside compiled code, on its way out to the host.
enum Failure {
    Error(anyhow::Error),
    Panic(Box<dyn Any + Send>),
}

/// The state of a call into compiled code, passed to every compiled function and helper.
///
/// Generated code only passes this on, so its layout doesn't matter. It is only accessed through
/// shared references, as calls nest: e.g. a helper calls a function that calls another helper.
pub(crate) struct JitCtx<'a> {
    /// The VM's globals, which generated code loads from here (see [`JitCtx::GLOBALS_OFFSET`]).
    globals: *const Slot,
    program: &'a JitProgram,
    progs: &'a Progs,
    compat: &'a Compat,
    state: &'a Inner,
    /// The host's context. Only one `JitCtx` uses it at a time: a builtin that calls back into
    /// QuakeC passes its own (reborrowed) context to a new `JitCtx` (see [`JitReentry`]).
    context: *mut (dyn ErasedContext + 'a),
    /// The current depth of nested QuakeC calls, shared with nested contexts like the
    /// interpreter's `Limits::depth`.
    depth: &'a Cell<usize>,
    failure: RefCell<Option<Failure>>,
    /// A value converted for the host by [`rt_prepare_value`], for [`rt_store_field`].
    pending_value: RefCell<Option<Value>>,
}

impl<'a> JitCtx<'a> {
    /// The offset of the address of the globals, for generated code.
    pub(crate) const GLOBALS_OFFSET: i32 = std::mem::offset_of!(JitCtx<'static>, globals) as i32;

    pub(crate) fn new(
        program: &'a JitProgram,
        progs: &'a Progs,
        compat: &'a Compat,
        state: &'a Inner,
        context: &'a mut dyn ErasedContext,
        depth: &'a Cell<usize>,
    ) -> Self {
        Self {
            // The globals are never reallocated, so their address stays valid.
            globals: state.globals().as_ptr().cast::<Slot>(),
            program,
            progs,
            compat,
            state,
            context,
            depth,
            failure: RefCell::default(),
            pending_value: RefCell::default(),
        }
    }

    fn context(&self) -> &dyn ErasedContext {
        // SAFETY: see `JitCtx::context`. No mutable reference to the context is live while
        // helpers run, except inside builtins, which have their own `JitCtx`.
        unsafe { &*self.context }
    }

    #[expect(clippy::mut_from_ref, reason = "see `JitCtx::context`")]
    fn context_mut(&self) -> &mut dyn ErasedContext {
        // SAFETY: as above. Callers don't hold this across anything that uses the context.
        unsafe { &mut *self.context }
    }

    /// Runs the body of a helper, storing any failure.
    fn guard(&self, body: impl FnOnce() -> anyhow::Result<u32>) -> u32 {
        let failure = match catch_unwind(AssertUnwindSafe(body)) {
            Ok(Ok(status)) => return status,
            Ok(Err(error)) => Failure::Error(error),
            Err(panic) => Failure::Panic(panic),
        };
        *self.failure.borrow_mut() = Some(failure);
        status::ERROR
    }

    /// Takes the failure stored by a helper or compiled function that returned
    /// [`status::ERROR`], resuming a panic.
    fn take_error(&self) -> anyhow::Error {
        match self.failure.borrow_mut().take() {
            Some(Failure::Error(error)) => error,
            Some(Failure::Panic(panic)) => resume_unwind(panic),
            None => anyhow::format_err!("Compiled QuakeC failed without an error. This is a bug!"),
        }
    }

    /// Runs the QuakeC function with index `index`, with arguments from `args`. This is the JIT's
    /// equivalent of `ExecutionCtx::execute_def`.
    pub(crate) fn call_qc(&self, index: i32, args: &ArgSource<'_>) -> anyhow::Result<[Slot; 3]> {
        let def = self.progs.functions.get_by_index(index)?;
        let compiled = usize::try_from(index)
            .ok()
            .and_then(|index| self.program.function(index));
        let (Some((compiled, initial_frame)), Some(qc)) = (compiled, def.as_qc()) else {
            anyhow::bail!("{} is not a QuakeC function", def.name);
        };
        let code = compiled
            .code
            .ok_or_else(|| anyhow::format_err!("{} was not compiled. This is a bug!", def.name))?;

        let depth = self.depth.get();
        if depth + 1 >= MAX_CALL_DEPTH {
            anyhow::bail!(
                "Call stack overflow calling {}: more than {MAX_CALL_DEPTH} nested calls",
                def.name,
            );
        }
        self.depth.set(depth + 1);

        let result = with_frame(initial_frame, |frame| {
            copy_args(self, qc, args, frame)?;

            let mut ret = [Slot::VOID; 3];
            let ctx = std::ptr::from_ref(self).cast::<JitCtx<'static>>();
            // SAFETY: `code` was compiled for this function, with this signature. The frame is as
            // large as the function's frame, which compiled code doesn't access past.
            let status = unsafe { code(ctx, frame.as_mut_ptr(), ret.as_mut_ptr()) };
            match status {
                status::OK => Ok(ret),
                _ => Err(self.take_error()),
            }
        });

        self.depth.set(depth);
        result.with_context(|| format!("in {}", def.name))
    }

    /// Runs a builtin with `num_args` arguments from `args`. This is the JIT's equivalent of
    /// `ExecutionCtx::enter_builtin`.
    pub(crate) fn call_builtin(
        &self,
        name: &QcString,
        builtin: &dyn ErasedFunction,
        num_args: usize,
        args: &ArgSource<'_>,
    ) -> anyhow::Result<[Slot; 3]> {
        let signature = builtin.dyn_signature()?;
        self.call_resolved(name, builtin, &signature, num_args, args)
    }

    /// Like [`JitCtx::call_builtin`], for a builtin whose signature is already known.
    pub(crate) fn call_resolved(
        &self,
        name: &QcString,
        builtin: &dyn ErasedFunction,
        signature: &[crate::Type],
        num_args: usize,
        args: &ArgSource<'_>,
    ) -> anyhow::Result<[Slot; 3]> {
        let params = ops::builtin_params(&View { ctx: self, args }, name, signature, num_args)?;

        let mut reentry = JitReentry {
            program: self.program,
            progs: self.progs,
            compat: self.compat,
            state: self.state,
            depth: self.depth,
        };
        let context = if builtin.dyn_needs_host() {
            access_cache::host_context(self.context_mut())
        } else {
            Ok(self.context_mut())
        };
        let value: VmValue = context
            .and_then(|context| {
                crate::userdata::call_builtin(
                    builtin,
                    FnCall {
                        context,
                        args: &RawArgs(params),
                        strings: &self.progs.string_table,
                        functions: &self.progs.functions,
                        reentry: &mut reentry,
                    },
                )
            })
            .with_context(|| format!("in builtin {name}"))?
            .into();

        let [a, b, c] = <[VmScalar; 3]>::from(value);
        Ok([
            self.state.to_slot(a)?,
            self.state.to_slot(b)?,
            self.state.to_slot(c)?,
        ])
    }

    /// Calls the function `function` from statement `pc` of the function with index `caller`.
    fn call(
        &self,
        function: VmFunctionRef,
        num_args: usize,
        caller: i32,
        pc: usize,
        args: &ArgSource<'_>,
    ) -> anyhow::Result<[Slot; 3]> {
        match function {
            VmFunctionRef::Ptr(ptr) => {
                if ptr.is_null() {
                    anyhow::bail!("NULL function");
                }

                let functions = &self.progs.functions;
                let Ok(def) = functions.get_by_index(ptr.0) else {
                    anyhow::bail!("NULL function ({})", ptr.0);
                };

                match def.as_qc() {
                    Some(_) => {
                        let first_statement = functions
                            .get_by_index(caller)
                            .map(|caller| usize::try_from(caller.offset).unwrap_or_default())?;
                        let site = CallSite::Statement(first_statement + pc);
                        self.compat.check_num_args(def, num_args, site)?;
                        self.call_qc(def.index, args)
                    }
                    None => {
                        let builtin = functions
                            .builtin_def(def.index)
                            .expect("Programmer error: function is neither QuakeC nor a builtin");
                        let resolved = functions.resolve_builtin(
                            self.compat.options.cache_builtins,
                            self.context(),
                            builtin,
                        )?;
                        self.call_resolved(
                            &builtin.name,
                            &*resolved.func,
                            &resolved.signature,
                            num_args,
                            args,
                        )
                    }
                }
            }
            VmFunctionRef::Extern(func) => {
                if func.is_null() {
                    anyhow::bail!("NULL function");
                }

                self.call_builtin(&ANONYMOUS_FUNCTION_NAME, &*func, num_args, args)
            }
        }
    }

    /// The global at `index`.
    fn global(&self, index: usize) -> anyhow::Result<Slot> {
        self.state
            .globals()
            .get(index)
            .map(Cell::get)
            .ok_or_else(|| anyhow::format_err!("Global {index} is out of range"))
    }
}

/// Runs `body` with a frame initialised to `initial`, reusing frames between calls.
fn with_frame<O>(initial: &[Slot], body: impl FnOnce(&mut [Slot]) -> O) -> O {
    thread_local! {
        static FRAMES: RefCell<Vec<Vec<Slot>>> = const { RefCell::new(Vec::new()) };
    }

    let mut frame = FRAMES.with_borrow_mut(Vec::pop).unwrap_or_default();
    frame.clear();
    frame.extend_from_slice(initial);
    let out = body(&mut frame);
    FRAMES.with_borrow_mut(|frames| frames.push(frame));
    out
}

/// Copies the arguments of a call to `function` into its frame, like `ExecutionCtx::execute_def`.
fn copy_args(
    ctx: &JitCtx<'_>,
    function: QcFunctionRef<'_>,
    args: &ArgSource<'_>,
    frame: &mut [Slot],
) -> anyhow::Result<()> {
    // Arguments are copied to consecutive addresses starting at the first local, which are always
    // in the frame (see `QcFunctionRef::frame_range`).
    let mut dst = 0;
    for (src, ty) in function_args().zip(&function.def.args) {
        let len = match ty.arg_size() {
            ArgSize::Scalar => 1,
            ArgSize::Vector => 3,
        };
        for i in 0..len {
            let slot = args.memory_get(ctx, usize::from(src.addr) + i)?;
            *frame
                .get_mut(dst)
                .expect("Programmer error: frame is too small for the arguments") = slot;
            dst += 1;
        }
    }

    Ok(())
}

/// The memory that a call reads its arguments from: the caller's view of the parameter slots.
pub(crate) enum ArgSource<'a> {
    /// A call from compiled QuakeC, with the caller's frame and last return value.
    Frame {
        frame: *const Slot,
        range: Range<usize>,
        last_ret: *const Slot,
    },
    /// A call from the host, or from a builtin. Like `CallArgs`, arguments that aren't passed are
    /// read from the global parameter slots.
    Host(&'a dyn QcMemory<Scalar = Option<VmScalar>>),
}

impl ArgSource<'_> {
    /// The value at `index`, without asking the host (like `ExecutionMemory::get`).
    fn memory_get(&self, ctx: &JitCtx<'_>, index: usize) -> anyhow::Result<Slot> {
        match self {
            Self::Frame {
                frame,
                range,
                last_ret,
            } => {
                if RETURN_ADDRS.contains(&index) {
                    // SAFETY: `last_ret` points to the caller's 3 return words.
                    return Ok(unsafe { *last_ret.add(index - RETURN_ADDRS.start) });
                }
                if range.contains(&index) {
                    // SAFETY: `frame` points to the caller's frame, which covers `range`.
                    return Ok(unsafe { *frame.add(index - range.start) });
                }
                ctx.global(index)
            }
            Self::Host(args) => {
                // Nothing has been returned in a call from the host.
                if RETURN_ADDRS.contains(&index) {
                    return Ok(Slot::VOID);
                }
                match args.get(index)? {
                    Some(value) => ctx.state.to_slot(value),
                    None => ctx.global(index),
                }
            }
        }
    }
}

/// Reads memory like the interpreter's statements do (asking the host first), for builtin
/// parameters.
struct View<'c, 'a> {
    ctx: &'c JitCtx<'a>,
    args: &'c ArgSource<'c>,
}

impl VmMemory for View<'_, '_> {
    fn read_scalar(&self, index: usize) -> anyhow::Result<VmScalar> {
        if self.ctx.progs.globals.is_host(index)
            && let Some(value) = host::get_scalar(self.ctx.context(), index)?
        {
            return Ok(value);
        }
        let slot = self.args.memory_get(self.ctx, index)?;
        self.ctx.state.to_scalar(slot)
    }

    fn read_vec3(&self, index: usize) -> anyhow::Result<Vec3> {
        if self.ctx.progs.globals.is_host(index)
            && let Some(value) = host::get_vec3(self.ctx.context(), index)?
        {
            return Ok(value);
        }

        let [x, y, z] = [index, index + 1, index + 2]
            .map(|i| Ok::<_, anyhow::Error>(f32::try_from(self.read_scalar(i)?)?));
        Ok(Vec3::new(x?, y?, z?))
    }
}

/// Calls back into compiled QuakeC from a builtin, with the same call depth.
struct JitReentry<'a> {
    program: &'a JitProgram,
    progs: &'a Progs,
    compat: &'a Compat,
    state: &'a Inner,
    depth: &'a Cell<usize>,
}

impl Reentry for JitReentry<'_> {
    fn call_qc(
        &mut self,
        context: &mut dyn ErasedContext,
        _name: &QcString,
        function: QcFunctionRef<'_>,
        args: &dyn QcMemory<Scalar = Option<VmScalar>>,
    ) -> anyhow::Result<[VmScalar; 3]> {
        let enabled = self.compat.options.cache_host_access;
        let entity_def = &self.progs.entity_def;
        let [a, b, c] = access_cache::with_access_cache(enabled, context, entity_def, |context| {
            JitCtx::new(
                self.program,
                self.progs,
                self.compat,
                self.state,
                context,
                self.depth,
            )
            .call_qc(function.def.index, &ArgSource::Host(args))
        })?;
        Ok([
            self.state.to_scalar(a)?,
            self.state.to_scalar(b)?,
            self.state.to_scalar(c)?,
        ])
    }
}

// Helpers =========================================================================================
//
// SAFETY (for all helpers): `ctx` is the `JitCtx` that compiled code was called with, and pointer
// arguments point to valid, aligned memory of the documented size, owned by compiled code (its
// stack, frame or return slots) or by `JitState` (the globals).

/// Converts `ctx` back to a reference.
///
/// # Safety
///
/// `ctx` must be the `JitCtx` that compiled code was called with.
unsafe fn ctx<'a>(ctx: *const JitCtx<'static>) -> &'a JitCtx<'a> {
    // SAFETY: the caller guarantees that this points to a live `JitCtx`. Its lifetime was erased
    // to pass it through compiled code, and is shortened back here.
    unsafe { &*ctx.cast::<JitCtx<'a>>() }
}

/// Raises an error that generated code detected itself, see [`fail`].
pub(crate) unsafe extern "C" fn rt_fail(ctx: *const JitCtx<'static>, kind: u32, arg: i64) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        Err(match kind {
            fail::NEGATIVE_ADDRESS => match usize::try_from(arg as i16) {
                Err(error) => error.into(),
                Ok(_) => anyhow::format_err!("Address {arg} is not negative. This is a bug!"),
            },
            fail::GLOBAL_OUT_OF_RANGE => anyhow::format_err!("Global {arg} is out of range"),
            fail::OUT_OF_BOUNDS => anyhow::format_err!("Out-of-bounds instruction access"),
            fail::ZERO_JUMP => anyhow::format_err!("Tried to jump with an offset of 0"),
            _ => anyhow::Error::msg(
                fail::MESSAGES
                    .get(arg as usize)
                    .copied()
                    .unwrap_or("Unknown JIT error. This is a bug!"),
            ),
        })
    })
}

/// Adds the context of the statement that failed to the stored error, like
/// `ExecutionCtx::execute_internal`. Returns [`status::ERROR`].
pub(crate) unsafe extern "C" fn rt_stmt_context(
    ctx: *const JitCtx<'static>,
    function: u32,
    pc: u32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        let mut failure = ctx.failure.borrow_mut();
        if let Some(Failure::Error(error)) = failure.take() {
            let statement = ctx
                .progs
                .functions
                .get_by_index(function as i32)
                .ok()
                .and_then(|def| def.as_qc())
                .and_then(|qc| qc.body.statements.get(pc as usize).copied());
            *failure = Some(Failure::Error(match statement {
                Some(statement) => error.context(format!(
                    "at statement {pc} ({} {} {} {})",
                    statement.opcode, statement.arg1, statement.arg2, statement.arg3
                )),
                None => error,
            }));
        }
        Ok(status::ERROR)
    })
}

/// Reads the host global at `addr` into `out`, falling back to `fallback` (null if it's out of
/// range) if the host doesn't provide it. If `swallow` is nonzero, errors read as `void` (for
/// `RETURN`).
pub(crate) unsafe extern "C" fn rt_host_get(
    ctx: *const JitCtx<'static>,
    addr: u64,
    fallback: *const Slot,
    out: *mut Slot,
    swallow: u32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        let read = || -> anyhow::Result<Slot> {
            let index = addr as usize;
            match host::get_scalar(ctx.context(), index)? {
                Some(value) => ctx.state.to_slot(value),
                // SAFETY: see above.
                None if !fallback.is_null() => Ok(unsafe { *fallback }),
                None => anyhow::bail!("Global {index} is out of range"),
            }
        };
        let slot = match read() {
            Ok(slot) => slot,
            Err(_) if swallow != 0 => Slot::VOID,
            Err(error) => return Err(error),
        };
        // SAFETY: see above.
        unsafe { *out = slot };
        Ok(status::OK)
    })
}

/// Stores `value` in the host global at `addr`, falling back to `fallback` (null if it's out of
/// range) if the host doesn't provide it.
pub(crate) unsafe extern "C" fn rt_host_set(
    ctx: *const JitCtx<'static>,
    addr: u64,
    value: *const Slot,
    fallback: *mut Slot,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        let index = addr as usize;
        // SAFETY: see above.
        let value = ctx.state.to_scalar(unsafe { *value })?;
        let strings = &ctx.progs.string_table;
        if let Some(value) = host::set_scalar(ctx.context_mut(), strings, index, value)? {
            if fallback.is_null() {
                anyhow::bail!("Global {index} is out of range");
            }
            // SAFETY: see above.
            unsafe { *fallback = ctx.state.to_slot(value)? };
        }
        Ok(status::OK)
    })
}

/// Reads the host vector global at `addr` into `out` (3 floats), or returns
/// [`status::UNHANDLED`].
pub(crate) unsafe extern "C" fn rt_host_get_vec(
    ctx: *const JitCtx<'static>,
    addr: u64,
    out: *mut f32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| match host::get_vec3(ctx.context(), addr as usize)? {
        Some(value) => {
            // SAFETY: see above.
            unsafe { out.cast::<[f32; 3]>().write(value.to_array()) };
            Ok(status::OK)
        }
        None => Ok(status::UNHANDLED),
    })
}

/// Stores a vector in the host global at `addr`, or returns [`status::UNHANDLED`].
pub(crate) unsafe extern "C" fn rt_host_set_vec(
    ctx: *const JitCtx<'static>,
    addr: u64,
    x: f32,
    y: f32,
    z: f32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        Ok(
            match host::set_vec3(ctx.context_mut(), addr as usize, Vec3::new(x, y, z))? {
                true => status::OK,
                false => status::UNHANDLED,
            },
        )
    })
}

/// Converts `slot` in place to the canonical representation of the type `ty` (one of
/// [`tag::FLOAT`], [`tag::STRING_ID`], [`tag::ENTITY`], [`tag::FUNC_INDEX`], [`tag::FIELD`] or
/// [`tag::ENTITY_FIELD`]), with the interpreter's conversion rules and errors.
pub(crate) unsafe extern "C" fn rt_cast(
    ctx: *const JitCtx<'static>,
    slot: *mut Slot,
    ty: u32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        // SAFETY: see above.
        let value = ctx.state.to_scalar(unsafe { *slot })?;
        let value = match ty {
            tag::FLOAT => VmScalar::Float(value.try_into()?),
            tag::STRING_ID => VmScalar::String(StringRef::try_from(value)?),
            tag::ENTITY => VmScalar::Entity(EntityRef::try_from(value)?),
            tag::FUNC_INDEX => VmScalar::Function(VmFunctionRef::try_from(value)?),
            tag::FIELD => FieldPtr::try_from(value)?.into(),
            tag::ENTITY_FIELD => {
                let EntityField { entity, field } = value.try_into()?;
                VmScalar::EntityField(entity, field)
            }
            _ => anyhow::bail!("Can't convert to JIT type {ty}. This is a bug!"),
        };
        // SAFETY: see above.
        unsafe { *slot = ctx.state.to_slot(value)? };
        Ok(status::OK)
    })
}

/// Tests `slot` as described by `mode` (see [`truth`]), writing 1 or 0 to `out`.
pub(crate) unsafe extern "C" fn rt_truth(
    ctx: *const JitCtx<'static>,
    slot: *const Slot,
    mode: u32,
    out: *mut u32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        // SAFETY: see above.
        let value = ctx.state.to_scalar(unsafe { *slot })?;
        let result = match mode {
            truth::IS_NULL => value.is_null(),
            _ => value.is_false(),
        };
        // SAFETY: see above.
        unsafe { *out = result.into() };
        Ok(status::OK)
    })
}

/// Writes whether two strings have the same contents (see `ops::string_content_eq`) to `out`.
pub(crate) unsafe extern "C" fn rt_string_eq(
    ctx: *const JitCtx<'static>,
    a: *const Slot,
    b: *const Slot,
    out: *mut u32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        // SAFETY: see above.
        let (a, b) = unsafe { (*a, *b) };
        let a = StringRef::try_from(ctx.state.to_scalar(a)?)?;
        let b = StringRef::try_from(ctx.state.to_scalar(b)?)?;
        let eq = ops::string_content_eq(&ctx.progs.string_table, &a, &b)?;
        // SAFETY: see above.
        unsafe { *out = eq.into() };
        Ok(status::OK)
    })
}

/// Writes whether a string is false for `NOT_S` to `out`.
pub(crate) unsafe extern "C" fn rt_string_not(
    ctx: *const JitCtx<'static>,
    s: *const Slot,
    out: *mut u32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        // SAFETY: see above.
        let s = StringRef::try_from(ctx.state.to_scalar(unsafe { *s })?)?;
        let is_false = ops::string_is_false(&ctx.progs.string_table, &s)?;
        // SAFETY: see above.
        unsafe { *out = is_false.into() };
        Ok(status::OK)
    })
}

/// Writes whether two functions are the same to `out`.
pub(crate) unsafe extern "C" fn rt_func_eq(
    ctx: *const JitCtx<'static>,
    a: *const Slot,
    b: *const Slot,
    out: *mut u32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        // SAFETY: see above.
        let (a, b) = unsafe { (*a, *b) };
        let a = VmFunctionRef::try_from(ctx.state.to_scalar(a)?)?;
        let b = VmFunctionRef::try_from(ctx.state.to_scalar(b)?)?;
        // SAFETY: see above.
        unsafe { *out = (a == b).into() };
        Ok(status::OK)
    })
}

/// The entity handle in an entity slot's payload.
fn entity(bits: u64) -> EntityRef {
    std::num::NonZeroU64::new(bits)
}

/// Loads a scalar entity field into `out`.
pub(crate) unsafe extern "C" fn rt_load_field(
    ctx: *const JitCtx<'static>,
    ent: u64,
    field: u64,
    out: *mut Slot,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        let def = &ctx.progs.entity_def;
        let value = ops::load_field_scalar(ctx.context(), def, entity(ent), field as u32 as i32)?;
        // SAFETY: see above.
        unsafe { *out = ctx.state.to_slot(value)? };
        Ok(status::OK)
    })
}

/// Loads a vector entity field into `out` (3 floats).
pub(crate) unsafe extern "C" fn rt_load_field_vec(
    ctx: *const JitCtx<'static>,
    ent: u64,
    field: u64,
    out: *mut f32,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        let def = &ctx.progs.entity_def;
        let value = ops::load_field_vector(ctx.context(), def, entity(ent), field as u32 as i32)?;
        // SAFETY: see above.
        unsafe { out.cast::<[f32; 3]>().write(value.to_array()) };
        Ok(status::OK)
    })
}

/// Converts `slot` to a host value for a following [`rt_store_field`].
pub(crate) unsafe extern "C" fn rt_prepare_value(
    ctx: *const JitCtx<'static>,
    slot: *const Slot,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        // SAFETY: see above.
        let value = ctx.state.to_scalar(unsafe { *slot })?;
        *ctx.pending_value.borrow_mut() = Some(scalar_to_value(value, &ctx.progs.string_table)?);
        Ok(status::OK)
    })
}

/// Stores the value from [`rt_prepare_value`] in the entity field that `field` points to.
pub(crate) unsafe extern "C" fn rt_store_field(
    ctx: *const JitCtx<'static>,
    field: *const Slot,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        let value = ctx
            .pending_value
            .borrow_mut()
            .take()
            .ok_or_else(|| anyhow::format_err!("No value to store. This is a bug!"))?;
        // SAFETY: see above.
        let field = EntityField::try_from(ctx.state.to_scalar(unsafe { *field })?)?;
        ops::store_field(ctx.context_mut(), &ctx.progs.entity_def, field, value)?;
        Ok(status::OK)
    })
}

/// Stores a vector in the entity field that `field` points to.
pub(crate) unsafe extern "C" fn rt_store_field_vec(
    ctx: *const JitCtx<'static>,
    x: f32,
    y: f32,
    z: f32,
    field: *const Slot,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        // SAFETY: see above.
        let field = EntityField::try_from(ctx.state.to_scalar(unsafe { *field })?)?;
        let value = Value::Vector(Vec3::new(x, y, z));
        ops::store_field(ctx.context_mut(), &ctx.progs.entity_def, field, value)?;
        Ok(status::OK)
    })
}

/// Runs `OP_STATE`.
pub(crate) unsafe extern "C" fn rt_state(
    ctx: *const JitCtx<'static>,
    frame: f32,
    think: *const Slot,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        // SAFETY: see above.
        let think = VmFunctionRef::try_from(ctx.state.to_scalar(unsafe { *think })?)?;
        ops::state(ctx.context_mut(), &ctx.progs.string_table, frame, think)?;
        Ok(status::OK)
    })
}

/// Calls the function in `function` with `num_args` arguments, from statement `pc` of the
/// function with index `caller`, whose frame and last return value are `frame` and `last_ret`.
/// The result is written to `last_ret`.
pub(crate) unsafe extern "C" fn rt_call(
    ctx: *const JitCtx<'static>,
    function: *const Slot,
    num_args: u32,
    caller: u32,
    pc: u32,
    frame: *const Slot,
    last_ret: *mut Slot,
) -> u32 {
    // SAFETY: see above.
    let ctx = unsafe { self::ctx(ctx) };
    ctx.guard(|| {
        // SAFETY: see above.
        let function = VmFunctionRef::try_from(ctx.state.to_scalar(unsafe { *function })?)?;
        let range = ctx
            .program
            .function(caller as usize)
            .map(|(caller, _)| caller.frame.clone())
            .unwrap_or_default();
        let args = ArgSource::Frame {
            frame,
            range,
            last_ret,
        };
        let ret = ctx.call(
            function,
            num_args as usize,
            caller as i32,
            pc as usize,
            &args,
        )?;
        // SAFETY: see above.
        unsafe { last_ret.cast::<[Slot; 3]>().write(ret) };
        Ok(status::OK)
    })
}

/// The host-facing entry points, shared by `JitProgram::run` and `JitProgram::run_dynamic`.
impl JitCtx<'_> {
    /// Runs `function`, called by the host with `args`. Like `ExecutionCtx::execute`.
    pub(crate) fn run(
        &self,
        function: crate::FunctionRef,
        args: &dyn QcMemory<Scalar = Option<VmScalar>>,
    ) -> anyhow::Result<[VmScalar; 3]> {
        let functions = &self.progs.functions;
        let def = functions.get(function)?;
        let source = ArgSource::Host(args);

        let slots = match def.as_qc() {
            Some(_) => {
                if let Some(passed) = args.num_args() {
                    self.compat
                        .check_num_args(def, passed, CallSite::Host(def.index))?;
                }
                self.call_qc(def.index, &source)?
            }
            // Running a builtin directly is allowed, it just runs the host's function.
            None => {
                let builtin = functions
                    .builtin_def(def.index)
                    .expect("Programmer error: function is neither QuakeC nor a builtin");
                let resolved = functions.resolve_builtin(
                    self.compat.options.cache_builtins,
                    self.context(),
                    builtin,
                )?;
                self.call_resolved(
                    &builtin.name,
                    &*resolved.func,
                    &resolved.signature,
                    def.args.len(),
                    &source,
                )?
            }
        };

        self.to_scalars(slots)
    }

    /// Runs a function provided by the host, as if called by QuakeC with `args`.
    pub(crate) fn run_dynamic(
        &self,
        function: &dyn ErasedFunction,
        args: &dyn QcMemory<Scalar = Option<VmScalar>>,
    ) -> anyhow::Result<[VmScalar; 3]> {
        let num_args = args.num_args().unwrap_or_default();
        let slots = self.call_builtin(
            &ANONYMOUS_FUNCTION_NAME,
            function,
            num_args,
            &ArgSource::Host(args),
        )?;
        self.to_scalars(slots)
    }

    fn to_scalars(&self, [a, b, c]: [Slot; 3]) -> anyhow::Result<[VmScalar; 3]> {
        Ok([
            self.state.to_scalar(a)?,
            self.state.to_scalar(b)?,
            self.state.to_scalar(c)?,
        ])
    }
}
