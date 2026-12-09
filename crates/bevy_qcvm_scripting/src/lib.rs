//! # `bevy_qcvm_scripting`
//!
//! QuakeC scripting for Bevy, hosting the [`qcvm`] VM directly.
//!
//! Several QuakeC VMs can run in the same world (e.g. a server's `progs.dat` and a client's
//! `csprogs.dat`). Each VM belongs to its own worldspawn entity, which has:
//!
//! - a [`QcVmConfig`], saying which defs the `progs.dat` is compiled against and which namespace
//!   its builtins are registered in;
//! - a [`QcStorageComponent`], which stores the VM's entity fields and globals (see [`QcStorage`]);
//! - a [`QcProgsHandle`] to load the VM from (or use [`load_vm`]).
//!
//! The loaded VM is the worldspawn's [`QcVmInstance`]. Entities belong to a single VM, through the
//! [`QcOwnedBy`] relationship to its worldspawn.
//!
//! Builtins are typed Rust functions, registered with [`NamespaceBuilder`]. Their arguments are
//! read straight from the VM (see [`FromQcArg`]), and those that need the world take a
//! [`QcCall`]. Call into QuakeC through the worldspawn's `EntityWorldMut`, with [`QcVmExt`].
//!
//! Unlike `bevy_mod_scripting_qcvm`, nothing goes through `bevy_mod_scripting`: there's no
//! reflection or `ScriptValue` conversion on the way into or out of QuakeC, and fields and
//! globals are accessed by offset.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

mod asset;
mod builtin;
mod compile_cache;
mod components;
mod config;
mod context;
mod function;
mod namespace;
mod plugin;
mod storage;
mod values;
mod vm;
mod vm_ext;

pub use qcvm;
pub use qcvm::{QcString, Value};

pub use crate::{
    asset::{QcProgs, QcProgsHandle, QcProgsLoader},
    builtin::{Pure, QcBuiltinFn, QcCall, WithCall},
    compile_cache::{QcCompileCache, prepare_vm},
    components::{QcEntity, QcField, QcOwnedBy, QcVmEntities, QcWorldspawn, RemovedEntities, vm_root},
    config::QcVmConfig,
    context::HostCtx,
    function::QcFunction,
    namespace::{BuiltinEntry, NamespaceBuilder, QcBuiltinRegistry},
    plugin::QcScriptingPlugin,
    storage::{HostGlobal, LayoutEntry, QcLayout, QcStorage, QcStorageComponent, StorageResult},
    values::{
        ArgContext, FromQcArg, FromQcReturn, IntoQcArgs, IntoQcValue, MaybeRemoved, QcArg, QcRest,
        QcStr,
    },
    vm::{QcVmInstance, QcVmLoadError, QcVmLoaded, load_vm},
    vm_ext::QcVmExt,
};
