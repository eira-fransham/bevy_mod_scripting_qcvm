//! Calling into QuakeC from the host.

use anyhow::Context as _;
use bevy_ecs::world::EntityWorldMut;

use crate::{FromQcReturn, IntoQcArgs, QcFunction, QcVmInstance};

/// Calling into the QuakeC VM of a worldspawn, from its [`EntityWorldMut`]:
///
/// ```ignore
/// let mut vm = world.entity_mut(worldspawn);
/// vm.call_named::<()>("StartFrame", ())?;
/// ```
///
/// This works the same from systems and from inside builtins (with
/// [`QcCall::world_mut`](crate::QcCall::world_mut)), where it runs QuakeC re-entrantly, though in
/// builtins [`QcCall::call`](crate::QcCall::call) is simpler. QuakeC runs with the whole world
/// (see [`EntityWorldMut::world_scope`]), so it may change or despawn the worldspawn itself.
pub trait QcVmExt {
    /// The loaded VM, if it is loaded.
    fn qc_instance(&self) -> Option<QcVmInstance>;

    /// Calls `function` with `args`, returning its result as `R`.
    fn call<R: FromQcReturn>(
        &mut self,
        function: impl Into<QcFunction>,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<R>;

    /// Calls the function named `name` with `args`, returning its result as `R`. It is an error
    /// if the `progs.dat` doesn't define it.
    fn call_named<R: FromQcReturn>(&mut self, name: &str, args: impl IntoQcArgs)
    -> anyhow::Result<R>;

    /// Calls the function named `name` with `args`, returning its result as `R`, or `None` if the
    /// `progs.dat` doesn't define it (e.g. for optional entry points).
    fn try_call_named<R: FromQcReturn>(
        &mut self,
        name: &str,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<Option<R>>;
}

/// The loaded VM of `entity`, or an error saying it isn't loaded.
fn loaded(entity: &EntityWorldMut<'_>) -> anyhow::Result<QcVmInstance> {
    entity
        .qc_instance()
        .with_context(|| format!("No QuakeC VM is loaded on {}", entity.id()))
}

impl QcVmExt for EntityWorldMut<'_> {
    fn qc_instance(&self) -> Option<QcVmInstance> {
        self.get::<QcVmInstance>().cloned()
    }

    fn call<R: FromQcReturn>(
        &mut self,
        function: impl Into<QcFunction>,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<R> {
        let instance = loaded(self)?;
        let function = function.into();
        self.world_scope(|world| instance.call(world, &function, args))
    }

    fn call_named<R: FromQcReturn>(
        &mut self,
        name: &str,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<R> {
        self.try_call_named(name, args)?
            .with_context(|| format!("The progs.dat doesn't define `{name}`"))
    }

    fn try_call_named<R: FromQcReturn>(
        &mut self,
        name: &str,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<Option<R>> {
        let instance = loaded(self)?;
        let Some(function) = instance.function(name) else {
            return Ok(None);
        };
        self.world_scope(|world| instance.call(world, &function, args))
            .with_context(|| format!("in {name}"))
            .map(Some)
    }
}
