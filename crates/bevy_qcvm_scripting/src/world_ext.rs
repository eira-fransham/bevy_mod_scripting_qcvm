//! Calling into QuakeC from the host.

use anyhow::Context as _;
use bevy_ecs::{entity::Entity, world::World};

use crate::{FromQcReturn, IntoQcArgs, QcFunction, QcVmInstance};

/// Calling into the QuakeC VMs of a world.
pub trait QcWorldExt {
    /// The VM whose worldspawn is `worldspawn`.
    fn qc(&mut self, worldspawn: Entity) -> QcVmMut<'_>;
}

impl QcWorldExt for World {
    fn qc(&mut self, worldspawn: Entity) -> QcVmMut<'_> {
        QcVmMut {
            world: self,
            worldspawn,
        }
    }
}

/// A QuakeC VM, with the world it runs in. See [`QcWorldExt::qc`].
///
/// This works the same from systems and from inside builtins (with
/// [`QcCall::world_mut`](crate::QcCall::world_mut)), where it runs QuakeC re-entrantly.
pub struct QcVmMut<'w> {
    world: &'w mut World,
    worldspawn: Entity,
}

impl QcVmMut<'_> {
    /// The loaded VM, if it is loaded.
    pub fn instance(&self) -> Option<QcVmInstance> {
        self.world.get::<QcVmInstance>(self.worldspawn).cloned()
    }

    /// Whether the VM is loaded.
    pub fn is_loaded(&self) -> bool {
        self.world.get::<QcVmInstance>(self.worldspawn).is_some()
    }

    fn loaded(&self) -> anyhow::Result<QcVmInstance> {
        self.instance()
            .with_context(|| format!("No QuakeC VM is loaded on {}", self.worldspawn))
    }

    /// Calls `function` with `args`, returning its result as `R`.
    pub fn call<R: FromQcReturn>(
        &mut self,
        function: impl Into<QcFunction>,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<R> {
        let instance = self.loaded()?;
        instance.call(self.world, &function.into(), args)
    }

    /// Calls the function named `name` with `args`, returning its result as `R`. It is an error
    /// if the `progs.dat` doesn't define it.
    pub fn call_named<R: FromQcReturn>(
        &mut self,
        name: &str,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<R> {
        self.try_call_named(name, args)?
            .with_context(|| format!("The progs.dat doesn't define `{name}`"))
    }

    /// Calls the function named `name` with `args`, returning its result as `R`, or `None` if the
    /// `progs.dat` doesn't define it (e.g. for optional entry points).
    pub fn try_call_named<R: FromQcReturn>(
        &mut self,
        name: &str,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<Option<R>> {
        let instance = self.loaded()?;
        let Some(function) = instance.function(name) else {
            return Ok(None);
        };
        instance
            .call(self.world, &function, args)
            .with_context(|| format!("in {name}"))
            .map(Some)
    }
}
