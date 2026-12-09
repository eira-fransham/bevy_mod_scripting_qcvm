//! The host side of a call into QuakeC.
//!
//! This is the only module with `unsafe` code: [`HostCtx`] holds a pointer to the world, because
//! `qcvm` requires contexts to be `'static`.

use std::{cell::RefCell, num::NonZero, ptr::NonNull, sync::Arc};

use bevy_ecs::{entity::Entity, world::World};
use qcvm::{
    BuiltinDef, EntityRef, EntityTypeDef, Type, Value,
    userdata::{AddrError, ErasedContext, ErasedFunction},
};

use crate::{
    QcFunction, QcStorage, QcVmInstance, RemovedEntities, components::vm_root, vm::QcVmShared,
};

/// The host's context while QuakeC runs: the world, and the VM that is running.
///
/// Builtins reach this through [`QcCall`](crate::QcCall).
pub struct HostCtx {
    /// The world that QuakeC is running in.
    ///
    /// This is a pointer rather than a reference because `qcvm` requires contexts to be `'static`.
    /// A `HostCtx` is only created by [`HostCtx::scope`], which borrows the world mutably for as
    /// long as the `HostCtx` lives and only lends it out by reference, so this is always valid
    /// and nothing else uses the world while it does. The world is only reached through
    /// [`HostCtx::world`] and [`HostCtx::world_mut`], which borrow `self` accordingly.
    world: NonNull<World>,
    shared: Arc<QcVmShared>,
    /// Entities that are known to belong to this VM, so that their owner isn't checked again.
    owned: RefCell<hashbrown::HashSet<Entity>>,
}

/// An entity argument that was removed, under [`RemovedEntities::Zero`]: the builtin isn't run.
#[derive(Debug)]
pub(crate) struct SkipBuiltin(pub(crate) Entity);

impl std::fmt::Display for SkipBuiltin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "entity {} was removed", self.0)
    }
}

impl std::error::Error for SkipBuiltin {}

impl HostCtx {
    /// Runs `run` with a context for `instance` in `world`.
    pub(crate) fn scope<O>(
        world: &mut World,
        instance: &QcVmInstance,
        run: impl FnOnce(&mut HostCtx) -> O,
    ) -> O {
        let mut ctx = HostCtx {
            world: NonNull::from(world),
            shared: instance.0.clone(),
            owned: Default::default(),
        };
        run(&mut ctx)
    }

    /// The world.
    pub fn world(&self) -> &World {
        // SAFETY: see `HostCtx::world`.
        unsafe { self.world.as_ref() }
    }

    /// The world, mutably. This can be used to call into QuakeC again (see
    /// [`QcWorldExt`](crate::QcWorldExt)).
    pub fn world_mut(&mut self) -> &mut World {
        // SAFETY: see `HostCtx::world`.
        unsafe { self.world.as_mut() }
    }

    /// The VM that is running.
    pub fn instance(&self) -> QcVmInstance {
        QcVmInstance(self.shared.clone())
    }

    /// The worldspawn of the VM that is running.
    pub fn worldspawn(&self) -> Entity {
        self.shared.worldspawn
    }

    /// The storage of the VM that is running.
    pub fn storage(&self) -> &Arc<dyn QcStorage> {
        &self.shared.storage
    }

    /// The entity that a QuakeC entity reference refers to (worldspawn for `world`).
    pub fn entity(&self, entity: EntityRef) -> Entity {
        self.shared.entity(entity)
    }

    /// The QuakeC entity reference to `entity` (`world` for worldspawn).
    pub fn entity_ref(&self, entity: Entity) -> EntityRef {
        self.shared.entity_ref(entity)
    }

    /// Whether `entity` was removed, and the VM treats removed entities as zero (see
    /// [`RemovedEntities::Zero`]).
    pub fn is_removed(&self, entity: Entity) -> bool {
        self.shared.removed_entities == RemovedEntities::Zero
            && entity != self.shared.worldspawn
            && self.world().get_entity(entity).is_err()
    }

    /// Checks that `entity` belongs to the VM that is running (or, if the VM allows it, that it
    /// was removed: see [`RemovedEntities`]), before it is passed to QuakeC.
    pub fn check_owner(&self, entity: Entity) -> anyhow::Result<()> {
        if entity == self.shared.worldspawn || self.owned.borrow().contains(&entity) {
            return Ok(());
        }

        let root = vm_root(self.world(), entity);
        if root == Some(self.shared.worldspawn) {
            self.owned.borrow_mut().insert(entity);
            Ok(())
        } else if self.is_removed(entity) {
            Ok(())
        } else {
            anyhow::bail!(
                "Entity {entity} belongs to a different QuakeC VM ({root:?}) than the one that is \
                 running ({})",
                self.shared.worldspawn
            )
        }
    }

    /// The storage and the world, borrowed at once (without cloning the storage's `Arc`).
    fn storage_and_world(&mut self) -> (&dyn QcStorage, &mut World) {
        // SAFETY: see `HostCtx::world`.
        (&*self.shared.storage, unsafe { self.world.as_mut() })
    }

    /// `result` of an access to `entity`, with errors from removed entities replaced by `zero`
    /// under [`RemovedEntities::Zero`].
    fn removed_or<T>(
        &self,
        entity: Entity,
        result: Result<T, AddrError<anyhow::Error>>,
        zero: impl FnOnce() -> T,
    ) -> Result<T, AddrError<anyhow::Error>> {
        match result {
            Err(AddrError::Other { .. }) if self.is_removed(entity) => Ok(zero()),
            other => other,
        }
    }
}

impl QcVmShared {
    pub(crate) fn entity(&self, entity: EntityRef) -> Entity {
        entity
            .map(|bits| Entity::from_bits(bits.get()))
            .unwrap_or(self.worldspawn)
    }

    pub(crate) fn entity_ref(&self, entity: Entity) -> EntityRef {
        if entity == self.worldspawn {
            None
        } else {
            Some(NonZero::new(entity.to_bits()).expect(
                "entities with all-zero bits can't be passed to QuakeC, as that is `world`",
            ))
        }
    }
}

impl ErasedContext for HostCtx {
    fn dyn_builtin(&self, def: &BuiltinDef) -> anyhow::Result<Arc<dyn ErasedFunction>> {
        let shared = &self.shared;
        let number = def.builtin_number();
        let canonical = number.and_then(|number| shared.defs.builtin_name(number));
        let progs_name = def.name.to_string_lossy().unwrap_or_default();
        let name = canonical.unwrap_or(&progs_name);

        shared
            .registry
            .get_by_id(shared.namespace, name)
            .map(|entry| entry.function)
            .ok_or_else(|| match number {
                Some(number) => anyhow::format_err!("No builtin `{name}` (#{number}) is registered"),
                None => anyhow::format_err!("No builtin `{name}` is registered"),
            })
    }

    fn dyn_state(&mut self, frame: f32, think_fn: Value) -> anyhow::Result<()> {
        let think = QcFunction::from_value(think_fn)?;
        let (storage, world) = self.storage_and_world();
        storage.state(world, frame, think)
    }

    fn dyn_entity_get(
        &self,
        erased_ent: EntityRef,
        field: u16,
        ty: Type,
        _entity_def: &EntityTypeDef,
    ) -> Result<Value, AddrError<anyhow::Error>> {
        let entity = self.entity(erased_ent);
        let result = self
            .shared
            .storage
            .get_field(self.world(), entity, field, ty);
        self.removed_or(entity, result, || Value::zero(ty))
    }

    fn dyn_entity_set(
        &mut self,
        erased_ent: EntityRef,
        field: u16,
        value: Value,
        _entity_def: &EntityTypeDef,
    ) -> Result<(), AddrError<anyhow::Error>> {
        let entity = self.entity(erased_ent);
        let (storage, world) = self.storage_and_world();
        let result = storage.set_field(world, entity, field, value);
        self.removed_or(entity, result, || ())
    }

    fn dyn_global(&self, def: u16, ty: Type) -> Result<Value, AddrError<anyhow::Error>> {
        self.shared.storage.get_global(self.world(), def, ty)
    }

    fn dyn_set_global(&mut self, def: u16, value: Value) -> Result<(), AddrError<anyhow::Error>> {
        let (storage, world) = self.storage_and_world();
        storage.set_global(world, def, value)
    }

    fn dyn_global_type(&self, def: u16) -> Option<Type> {
        self.shared
            .layout
            .global(def, Type::AnyScalar)
            .map(|entry| entry.value_type())
    }
}
