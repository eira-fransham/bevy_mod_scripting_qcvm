//! Everything that compiled code depends on, so that it can be shared between VMs.

use super::resolve::GlobalLayout;
use crate::{Compat, VmOptions, load::Progs, progs::functions::FunctionDef};

/// A copy of everything in a VM that [`codegen`](super::codegen) reads.
///
/// Code compiled from these inputs is only run by VMs whose inputs are equal, which is what makes
/// sharing it sound: e.g. the number of globals bounds the addresses that the code accesses, so
/// running it with fewer globals would access memory outside of them. Inputs are compared exactly,
/// never by hash, so that a `progs.dat` can't be crafted to match code compiled for another.
#[derive(Debug)]
pub(crate) struct CodeInputs {
    /// Every function, with its statements and frame.
    functions: Box<[FunctionDef]>,
    num_globals: usize,
    /// See `GlobalRegistry::host_mask`.
    host: Box<[bool]>,
    /// Not currently read by codegen, but cheap to compare, so that codegen can start depending on
    /// options without having to remember to add them here.
    options: VmOptions,
}

impl CodeInputs {
    pub(crate) fn new(progs: &Progs, compat: &Compat) -> Self {
        Self {
            functions: progs.functions.iter().cloned().collect(),
            num_globals: progs.globals.len(),
            host: progs.globals.host_mask().into(),
            options: compat.options.clone(),
        }
    }

    /// Whether these are the inputs of `progs` and `compat`.
    pub(crate) fn matches(&self, progs: &Progs, compat: &Compat) -> bool {
        self.num_globals == progs.globals.len()
            && *self.host == *progs.globals.host_mask()
            && self.options == compat.options
            && self.functions.iter().eq(progs.functions.iter())
    }

    /// Every function, by index.
    pub(crate) fn functions(&self) -> &[FunctionDef] {
        &self.functions
    }
}

impl GlobalLayout for CodeInputs {
    fn len(&self) -> usize {
        self.num_globals
    }

    fn is_host(&self, index: usize) -> bool {
        self.host.get(index).copied().unwrap_or(false)
    }
}
