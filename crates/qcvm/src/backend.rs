//! Chooses how QuakeC is executed (see [`Backend`]).
//!
//! Apart from `Cargo.toml` and the `mod jit;` declaration, this is the only place that depends on
//! whether the `jit` feature is enabled. Without it, [`JitProgram`] is an uninhabited stub, so the
//! rest of the crate can be written against the JIT unconditionally.

#[cfg(feature = "jit")]
use std::sync::OnceLock;
use std::{fmt, sync::Arc};

use crate::{Backend, Compat, load::Progs};

#[cfg(feature = "jit")]
pub(crate) use crate::jit::{JitCode, JitProgram};
#[cfg(not(feature = "jit"))]
pub(crate) use stub::{JitCode, JitProgram};

/// The native code that the JIT backend compiled a `progs.dat` to, which other VMs loaded from the
/// same `progs.dat` can reuse instead of compiling it again (see [`QcVm::prepare_with`]). This is
/// cheap to clone, and the code is freed once no VM or clone uses it.
///
/// Get one from a prepared VM with [`QcVm::compiled`]. Without the `jit` feature there is no way to
/// get one, but the type still exists, so that hosts can be written without depending on the
/// feature.
///
/// [`QcVm::prepare_with`]: crate::QcVm::prepare_with
/// [`QcVm::compiled`]: crate::QcVm::compiled
#[derive(Clone)]
pub struct CompiledProgs(Arc<JitCode>);

impl fmt::Debug for CompiledProgs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("CompiledProgs").field(&self.0).finish()
    }
}

/// The VM's execution engine.
#[derive(Debug)]
pub(crate) enum Engine {
    /// Statements are interpreted directly, see `ExecutionCtx::execute_internal`.
    Interpreter,
    /// The `progs.dat` is compiled once, on first use (or by `QcVm::prepare`). A failure is kept,
    /// so that every call into QuakeC returns it.
    #[cfg(feature = "jit")]
    Jit(OnceLock<Result<Box<JitProgram>, Arc<anyhow::Error>>>),
}

impl Engine {
    /// The engine for `backend`. Without the `jit` feature, [`Backend::Jit`] must already have been
    /// rejected (see `QcVm::load_with_options`), and falls back to the interpreter here.
    pub(crate) fn new(backend: Backend) -> Self {
        match backend {
            Backend::Interpreter => Self::Interpreter,
            #[cfg(feature = "jit")]
            Backend::Jit => Self::Jit(OnceLock::new()),
            #[cfg(not(feature = "jit"))]
            Backend::Jit => Self::Interpreter,
        }
    }

    /// The compiled program, compiling it first if needed. Returns `None` for the interpreter.
    pub(crate) fn prepare(
        &self,
        progs: &Progs,
        compat: &Compat,
    ) -> anyhow::Result<Option<&JitProgram>> {
        match self {
            Self::Interpreter => {
                let _ = (progs, compat);
                Ok(None)
            }
            #[cfg(feature = "jit")]
            Self::Jit(program) => {
                match program.get_or_init(|| JitProgram::compile(progs, compat).map_err(Arc::new)) {
                    Ok(program) => Ok(Some(program)),
                    Err(e) => Err(anyhow::format_err!("{e:#}")),
                }
            }
        }
    }

    /// Like [`Engine::prepare`], but runs `code` rather than compiling, if it was compiled for
    /// `progs` and `compat`. Returns whether `code` is used: it isn't if the engine was already
    /// prepared, or if it doesn't match (in which case the `progs.dat` is compiled as usual).
    pub(crate) fn prepare_with(
        &self,
        progs: &Progs,
        compat: &Compat,
        code: &CompiledProgs,
    ) -> anyhow::Result<bool> {
        match self {
            Self::Interpreter => {
                let _ = (progs, compat, code);
                Ok(false)
            }
            #[cfg(feature = "jit")]
            Self::Jit(program) => {
                let mut reused = false;
                let program = program.get_or_init(|| {
                    if code.0.matches(progs, compat) {
                        reused = true;
                        JitProgram::new(code.0.clone(), progs, compat)
                    } else {
                        JitProgram::compile(progs, compat)
                    }
                    .map_err(Arc::new)
                });
                match program {
                    Ok(_) => Ok(reused),
                    Err(e) => Err(anyhow::format_err!("{e:#}")),
                }
            }
        }
    }

    /// The code of the compiled program, for other VMs to share (see [`Engine::prepare_with`]).
    pub(crate) fn compiled_code(&self) -> Option<CompiledProgs> {
        self.compiled()
            .map(|program| CompiledProgs(program.code().clone()))
    }

    /// The compiled program, if the JIT is used and has already compiled the `progs.dat`.
    ///
    /// Until then, globals are stored in the [`GlobalRegistry`](crate::progs::globals::GlobalRegistry)
    /// like for the interpreter, and the JIT takes their values from it when it compiles.
    pub(crate) fn compiled(&self) -> Option<&JitProgram> {
        match self {
            Self::Interpreter => None,
            #[cfg(feature = "jit")]
            Self::Jit(program) => program.get().and_then(|program| program.as_deref().ok()),
        }
    }

    /// Discards any compiled code (e.g. because the host globals changed), moving the values of
    /// the globals back into `progs` so that they're kept when the program is recompiled.
    pub(crate) fn invalidate(&mut self, progs: &Progs) {
        match self {
            Self::Interpreter => {
                let _ = progs;
            }
            #[cfg(feature = "jit")]
            Self::Jit(program) => {
                if let Some(Ok(program)) = program.take() {
                    program.write_back_globals(progs);
                }
            }
        }
    }
}

/// Stands in for the JIT when the `jit` feature is disabled: as it can't be constructed, none of
/// its methods can be called.
#[cfg(not(feature = "jit"))]
mod stub {
    use crate::{
        Compat, FunctionRef, QcMemory,
        load::Progs,
        progs::VmScalar,
        userdata::{ErasedContext, ErasedFunction},
    };

    #[derive(Debug)]
    pub(crate) enum JitProgram {}

    #[derive(Debug)]
    pub(crate) enum JitCode {}

    impl JitProgram {
        pub(crate) fn code(&self) -> &std::sync::Arc<JitCode> {
            match *self {}
        }

        pub(crate) fn run(
            &self,
            _: &Progs,
            _: &Compat,
            _: &mut dyn ErasedContext,
            _: FunctionRef,
            _: &dyn QcMemory<Scalar = Option<VmScalar>>,
        ) -> anyhow::Result<[VmScalar; 3]> {
            match *self {}
        }

        pub(crate) fn run_dynamic(
            &self,
            _: &Progs,
            _: &Compat,
            _: &mut dyn ErasedContext,
            _: &dyn ErasedFunction,
            _: &dyn QcMemory<Scalar = Option<VmScalar>>,
        ) -> anyhow::Result<[VmScalar; 3]> {
            match *self {}
        }

        pub(crate) fn global(&self, _: usize) -> anyhow::Result<VmScalar> {
            match *self {}
        }

        pub(crate) fn set_global(&self, _: &Progs, _: usize, _: VmScalar) -> anyhow::Result<()> {
            match *self {}
        }

        pub(crate) fn reset_globals(&self, _: &Progs) {
            match *self {}
        }
    }
}
