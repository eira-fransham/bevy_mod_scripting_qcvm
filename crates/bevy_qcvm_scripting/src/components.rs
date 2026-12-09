//! Components that tie entities to the QuakeC VM they belong to.

use bevy_ecs::{component::Component, entity::Entity, world::World};
use bevy_reflect::{Reflect, std_traits::ReflectDefault};

/// Marker component for individual entities controlled by QuakeC.
#[derive(Component, Reflect, Default)]
pub struct QcEntity;

/// Marker component for the worldspawn entity of a QuakeC VM, where its globals and
/// configuration are.
///
/// Worldspawn is the root of its VM: every other entity of the VM is [`QcOwnedBy`] it.
#[derive(Component, Reflect, Default)]
pub struct QcWorldspawn;

/// The QuakeC VM that an entity belongs to, by its worldspawn.
///
/// Every [`QcEntity`] other than worldspawn itself must have this, and QuakeC can only access
/// entities that belong to its own VM. Despawning a worldspawn despawns every entity that it owns.
#[derive(Component, Reflect, Debug, Clone, Copy, PartialEq, Eq)]
#[relationship(relationship_target = QcVmEntities)]
pub struct QcOwnedBy(pub Entity);

/// The entities owned by a QuakeC VM's worldspawn (see [`QcOwnedBy`]).
#[derive(Component, Debug, Default)]
#[relationship_target(relationship = QcOwnedBy, linked_spawn)]
pub struct QcVmEntities(Vec<Entity>);

impl QcVmEntities {
    /// The entities owned by the VM, in no particular order.
    pub fn iter(&self) -> impl Iterator<Item = Entity> + '_ {
        self.0.iter().copied()
    }
}

/// The worldspawn of the QuakeC VM that `entity` belongs to: `entity` itself for worldspawns, and
/// the target of [`QcOwnedBy`] for other entities. Entities that don't belong to a VM return `None`.
pub fn vm_root(world: &World, entity: Entity) -> Option<Entity> {
    let entity_ref = world.get_entity(entity).ok()?;
    if entity_ref.contains::<QcWorldspawn>() {
        Some(entity)
    } else {
        entity_ref.get::<QcOwnedBy>().map(|owner| owner.0)
    }
}

/// What happens when QuakeC uses an entity that no longer exists (e.g. one that it removed, which
/// it still has in a field or global).
///
/// Entities that belong to another VM are always an error, whatever this is.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RemovedEntities {
    /// Using a removed entity is an error.
    #[default]
    Error,
    /// Quake's behavior, where removed entities stay valid (their edicts are only freed): their
    /// fields read as zero, writes to them are dropped, and builtins that are passed one warn and
    /// return zero without running (unless they take it as a `MaybeRemoved`).
    Zero,
}

/// A reference to an entity field (QuakeC's `.float` etc.), by its offset (see
/// [`qcvm::FieldRef`]). This is e.g. the field argument of Quake's `find`.
#[derive(Reflect, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[reflect(Clone, Debug, PartialEq, Hash, Default)]
pub struct QcField(pub u16);

impl From<QcField> for qcvm::FieldRef {
    fn from(value: QcField) -> Self {
        Self { offset: value.0 }
    }
}

impl From<qcvm::FieldRef> for QcField {
    fn from(value: qcvm::FieldRef) -> Self {
        Self(value.offset)
    }
}
