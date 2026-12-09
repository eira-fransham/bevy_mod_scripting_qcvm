//! The configuration of a VM, on its worldspawn.

use std::{any::TypeId, fmt, sync::Arc};

use bevy_ecs::component::Component;
use qcvm::QcDefs;

use crate::RemovedEntities;

/// The configuration of a QuakeC VM, which must be on its worldspawn entity before it is loaded.
#[derive(Component, Clone)]
pub struct QcVmConfig {
    /// The defs that the `progs.dat` is compiled against, e.g. `qcvm_defs_quake1::Quake1`.
    /// `progs.dat`s with a different CRC fail to load.
    pub defs: Arc<dyn QcDefs>,
    /// The namespace (the [`TypeId`] of a type, as for
    /// [`NamespaceBuilder`](crate::NamespaceBuilder)) that builtins are looked up in.
    pub builtin_namespace: TypeId,
    /// The options that the `progs.dat` is loaded with. The defaults are strict; see
    /// [`qcvm::VmOptions`]. [`qcvm::VmOptions::cache_builtins`] is always turned on, as builtins
    /// resolve to the same function for as long as the VM is loaded.
    pub options: qcvm::VmOptions,
    /// Globals that the `progs.dat` may define for itself (i.e. that aren't in [`Self::defs`]) but
    /// that are stored by the host, like the globals in the defs. These are found by name, as
    /// they are at whatever address the `progs.dat` puts them. This is for engine extension
    /// globals, e.g. CSQC's `cltime`, which mods compiled against older defs declare themselves.
    pub host_globals: &'static [&'static str],
    /// What happens when QuakeC uses an entity that no longer exists. The default is strict; see
    /// [`RemovedEntities`].
    pub removed_entities: RemovedEntities,
}

impl fmt::Debug for QcVmConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QcVmConfig")
            .field("defs", &self.defs)
            .field("builtin_namespace", &self.builtin_namespace)
            .field("options", &self.options)
            .field("host_globals", &self.host_globals)
            .field("removed_entities", &self.removed_entities)
            .finish()
    }
}

impl QcVmConfig {
    /// A configuration for `progs.dat`s compiled against `defs`, with builtins registered in the
    /// namespace `N` and the default (strict) options.
    pub fn new<N: 'static>(defs: Arc<dyn QcDefs>) -> Self {
        Self {
            defs,
            builtin_namespace: TypeId::of::<N>(),
            options: Default::default(),
            host_globals: &[],
            removed_entities: Default::default(),
        }
    }

    /// Sets the options that the `progs.dat` is loaded with.
    pub fn with_options(mut self, options: qcvm::VmOptions) -> Self {
        self.options = options;
        self
    }

    /// Sets the globals that the host stores even though they aren't in the defs (see
    /// [`QcVmConfig::host_globals`]).
    pub fn with_host_globals(mut self, host_globals: &'static [&'static str]) -> Self {
        self.host_globals = host_globals;
        self
    }

    /// Sets what happens when QuakeC uses an entity that no longer exists (see
    /// [`QcVmConfig::removed_entities`]).
    pub fn with_removed_entities(mut self, removed_entities: RemovedEntities) -> Self {
        self.removed_entities = removed_entities;
        self
    }
}
