//! The Cranelift JIT backend, see [`Backend::Jit`](crate::Backend::Jit).
//!
//! - [`abi`]: how values are laid out in memory shared with generated code.
//! - [`state`]: the JIT's global memory, and the tables its values index into.
//! - [`cfg`]: splitting functions into basic blocks.
//! - [`resolve`]: where each operand is stored, following the interpreter's lookup rules.
//! - [`codegen`]: lowering functions to Cranelift IR.
//! - [`runtime`]: calls between functions, and the helpers that generated code calls.
//!
//! Every QuakeC function is compiled up front, and calls between them go through
//! [`runtime::rt_call`], which checks the call like the interpreter does.

mod abi;
mod cfg;
mod codegen;
mod resolve;
mod runtime;
mod state;

use std::{cell::Cell, fmt};

use anyhow::Context as _;
use cranelift_codegen::settings::{self, Configurable as _};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module as _};

use crate::{
    Compat, FunctionRef, QcMemory,
    load::Progs,
    progs::VmScalar,
    userdata::{ErasedContext, ErasedFunction},
};

/// A `progs.dat` compiled to native code, along with the globals that the code runs against.
pub(crate) struct JitProgram {
    /// Kept alive (and never changed) for as long as the generated code may run.
    _code: CodeMemory,
    state: state::JitState,
    /// Every function, by index.
    functions: Box<[runtime::CompiledFn]>,
}

impl fmt::Debug for JitProgram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JitProgram")
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

impl JitProgram {
    /// Compiles `progs`. The globals start with their current values in `progs`.
    pub(crate) fn compile(progs: &Progs, compat: &Compat) -> anyhow::Result<Box<Self>> {
        let _ = compat;
        if size_of::<usize>() != 8 {
            anyhow::bail!("The JIT backend only supports 64-bit machines");
        }

        let mut module = new_module()?;
        let state = state::JitState::new(progs)?;
        let inner = state.lock();
        // The globals are never reallocated, so generated code can use their address directly.
        let globals = inner.globals().as_ptr().cast::<abi::Slot>();

        let call_conv = module.isa().default_call_conv();
        let sig = codegen::signature(call_conv);
        let mut ctx = module.make_context();
        let mut builder_ctx = FunctionBuilderContext::new();
        let mut ids = Vec::new();

        for def in progs.functions.iter() {
            let Some(function) = def.as_qc() else {
                ids.push(None);
                continue;
            };

            let id = module.declare_function(&format!("qc{}", def.index), Linkage::Local, &sig)?;
            ctx.func.signature = sig.clone();
            let builder = FunctionBuilder::new(&mut ctx.func, &mut builder_ctx);
            codegen::FunctionCompiler::compile(
                builder,
                call_conv,
                progs,
                function,
                globals,
                module.target_config(),
            );
            module
                .define_function(id, &mut ctx)
                .with_context(|| format!("Failed to compile {}", def.name))?;
            module.clear_context(&mut ctx);
            ids.push(Some(id));
        }

        module.finalize_definitions()?;

        let functions = progs
            .functions
            .iter()
            .zip(ids)
            .map(|(def, id)| {
                let code = id.map(|id| {
                    let code = module.get_finalized_function(id);
                    // SAFETY: the function was compiled with `codegen::signature`, which matches
                    // `NativeFn`.
                    unsafe { std::mem::transmute::<*const u8, runtime::NativeFn>(code) }
                });
                let frame = def.as_qc().map(|f| f.frame_range()).unwrap_or_default();
                let mut initial_frame = progs
                    .globals
                    .maximal_initial_range(frame.clone())
                    .iter()
                    .map(|value| inner.to_slot(value.clone()))
                    .collect::<anyhow::Result<Vec<_>>>()?;
                initial_frame.resize(frame.len(), abi::Slot::VOID);

                Ok(runtime::CompiledFn {
                    code,
                    frame,
                    initial_frame: initial_frame.into(),
                })
            })
            .collect::<anyhow::Result<_>>()?;

        drop(inner);
        Ok(Box::new(Self {
            _code: CodeMemory(Some(module)),
            state,
            functions,
        }))
    }

    pub(crate) fn run(
        &self,
        progs: &Progs,
        compat: &Compat,
        context: &mut dyn ErasedContext,
        function: FunctionRef,
        args: &dyn QcMemory<Scalar = Option<VmScalar>>,
    ) -> anyhow::Result<[VmScalar; 3]> {
        let state = self.state.lock();
        let _run = state.enter();
        let depth = Cell::new(0);
        runtime::JitCtx::new(self, progs, compat, &state, context, &depth).run(function, args)
    }

    pub(crate) fn run_dynamic(
        &self,
        progs: &Progs,
        compat: &Compat,
        context: &mut dyn ErasedContext,
        function: &dyn ErasedFunction,
        args: &dyn QcMemory<Scalar = Option<VmScalar>>,
    ) -> anyhow::Result<[VmScalar; 3]> {
        let state = self.state.lock();
        let _run = state.enter();
        let depth = Cell::new(0);
        runtime::JitCtx::new(self, progs, compat, &state, context, &depth)
            .run_dynamic(function, args)
    }

    /// The value of a global stored in the VM.
    pub(crate) fn global(&self, index: usize) -> anyhow::Result<VmScalar> {
        self.state.lock().global(index)
    }

    /// Sets a global stored in the VM.
    pub(crate) fn set_global(
        &self,
        progs: &Progs,
        index: usize,
        value: VmScalar,
    ) -> anyhow::Result<()> {
        let _ = progs;
        self.state.lock().set_global(index, value)
    }

    /// Resets every global to its value in the `progs.dat`.
    pub(crate) fn reset_globals(&self, progs: &Progs) {
        // This only fails if the globals don't match `progs`, which they were created from.
        let result = self.state.lock().reset_globals(progs);
        debug_assert!(result.is_ok(), "{result:?}");
    }

    /// Stores the values of the globals back in `progs`, before the program is discarded.
    pub(crate) fn write_back_globals(&self, progs: &Progs) {
        let state = self.state.lock();
        for index in 0..progs.globals.len() {
            // This only fails if the globals don't match `progs`, which they were created from.
            let result = state
                .global(index)
                .and_then(|value| progs.globals.set_value(index, value));
            debug_assert!(result.is_ok(), "{result:?}");
        }
    }
}

/// Owns the memory that generated code is in.
struct CodeMemory(Option<JITModule>);

// SAFETY: once finalized, the module is never used again other than to free its memory on drop,
// so it is never accessed from two threads at once. The generated code it holds is immutable, and
// only accesses memory through the pointers it is passed.
unsafe impl Send for CodeMemory {}
// SAFETY: see above: `&CodeMemory` gives no access to the module.
unsafe impl Sync for CodeMemory {}

impl Drop for CodeMemory {
    fn drop(&mut self) {
        if let Some(module) = self.0.take() {
            // SAFETY: function pointers into the module are only held by the `JitProgram` that
            // owns it (and by its callers, which borrow it), so none outlive this.
            unsafe { module.free_memory() };
        }
    }
}

/// Creates an empty JIT module for the host machine.
fn new_module() -> anyhow::Result<JITModule> {
    let mut flags = settings::builder();
    flags.set("opt_level", "speed")?;
    // Native stack overflow would be a crash, so probe large frames as a backstop to the call
    // depth limit.
    flags.enable("enable_probestack")?;
    let isa = cranelift_native::builder()
        .map_err(|e| anyhow::format_err!("The JIT backend doesn't support this machine: {e}"))?
        .finish(settings::Flags::new(flags))?;

    Ok(JITModule::new(JITBuilder::with_isa(
        isa,
        cranelift_module::default_libcall_names(),
    )))
}

#[cfg(test)]
mod tests {
    use cranelift_codegen::ir::{AbiParam, InstBuilder as _, types};
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
    use cranelift_module::{Linkage, Module as _};

    /// Cranelift can generate and run code on this machine.
    #[test]
    fn smoke() {
        let mut module = super::new_module().unwrap();
        let mut ctx = module.make_context();
        ctx.func.signature.params.push(AbiParam::new(types::F32));
        ctx.func.signature.returns.push(AbiParam::new(types::F32));
        let id = module
            .declare_function("double", Linkage::Local, &ctx.func.signature)
            .unwrap();

        let mut fctx = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
        let block = b.create_block();
        b.append_block_params_for_function_params(block);
        b.switch_to_block(block);
        b.seal_block(block);
        let x = b.block_params(block)[0];
        let y = b.ins().fadd(x, x);
        b.ins().return_(&[y]);
        b.finalize(module.target_config());

        module.define_function(id, &mut ctx).unwrap();
        module.finalize_definitions().unwrap();
        let code = module.get_finalized_function(id);
        // SAFETY: the function was declared with this signature.
        let double: extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(code) };
        assert_eq!(double(1.25), 2.5);
        // SAFETY: `double` isn't used again.
        unsafe { module.free_memory() };
    }

    /// Globals keep their values across compiling, reading, writing and discarding the program.
    #[test]
    fn globals_round_trip() {
        use crate::{QcVm, Value, VmOptions};

        let progs = include_bytes!("../../benches/fixtures/bench.dat");
        let mut vm = QcVm::load_with_options(
            std::io::Cursor::new(&progs[..]),
            &crate::BuiltinListDefs(&[]),
            VmOptions {
                backend: crate::Backend::Jit,
                ..VmOptions::default()
            },
        )
        .unwrap();

        // Find a float global that isn't provided by the host.
        let addr = vm
            .global_defs()
            .iter()
            .find(|def| matches!(vm.global(def.offset), Ok(Value::Float(_))))
            .map(|def| def.offset)
            .expect("no float globals");

        // Set before compiling, so stored in the registry and copied into the JIT.
        vm.set_global(addr, Value::Float(12.5)).unwrap();
        vm.prepare().unwrap();
        assert_eq!(vm.global(addr).unwrap(), Value::Float(12.5));

        // Set in the JIT, and copied back when the program is discarded.
        vm.set_global(addr, Value::Float(-3.)).unwrap();
        vm.add_host_globals([]);
        assert_eq!(vm.global(addr).unwrap(), Value::Float(-3.));

        vm.prepare().unwrap();
        vm.reset_globals();
        assert_eq!(vm.global(addr).unwrap(), vm.initial_global(addr).unwrap());
    }
}
