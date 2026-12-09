//! Where a VM's entity fields and globals are stored.

use std::{any::Any, fmt, sync::Arc};

use bevy_ecs::{component::Component, entity::Entity, world::World};
use qcvm::{EntityRef, QcDefs, Type, Value, VectorField, userdata::AddrError};

use crate::QcFunction;

/// The result of getting a field or global from a [`QcStorage`].
pub type StorageResult<T> = Result<T, AddrError<anyhow::Error>>;

/// Where a VM's entity fields and host globals are stored.
///
/// Fields and globals are addressed by their offset in the `progs.dat`, along with the type they
/// are accessed as (a vector, or a single scalar, which may be a component of a vector). Use
/// [`QcStorage::bind`] to turn offsets into whatever the storage indexes by, once per load, with
/// the names and types from the [`QcLayout`], so that accesses don't look anything up by name.
///
/// Every method is given the world. Methods that take an entity are only called with entities
/// that belong to the VM (worldspawn is passed as itself).
///
/// QuakeC may cache fields and globals between builtin calls (see
/// [`qcvm::VmOptions::cache_host_access`]), so `set_field` and `set_global` must only change that
/// field or global, and store the value as it is (so that getting it returns the same value).
pub trait QcStorage: Any + Send + Sync + 'static {
    /// Called when a VM is (re)loaded with this storage, before any QuakeC runs, with the fields
    /// and globals of its `progs.dat`.
    fn bind(&self, world: &mut World, layout: &QcLayout) -> anyhow::Result<()> {
        let _ = (world, layout);
        Ok(())
    }

    /// Gets the field at `offset` of `entity`, accessed as `ty`.
    fn get_field(&self, world: &World, entity: Entity, offset: u16, ty: Type)
    -> StorageResult<Value>;

    /// Sets the field at `offset` of `entity`. The type of `value` is the type it is accessed as.
    fn set_field(
        &self,
        world: &mut World,
        entity: Entity,
        offset: u16,
        value: Value,
    ) -> StorageResult<()>;

    /// Gets the global at `offset`, accessed as `ty`. Only globals that the host stores (the
    /// globals of the defs, and [`QcVmConfig::host_globals`](crate::QcVmConfig::host_globals))
    /// are asked for. Returning [`AddrError::OutOfRange`] reads it from the VM's memory instead.
    fn get_global(&self, world: &World, offset: u16, ty: Type) -> StorageResult<Value>;

    /// Sets the global at `offset`. Returning [`AddrError::OutOfRange`] stores it in the VM's
    /// memory instead.
    fn set_global(&self, world: &mut World, offset: u16, value: Value) -> StorageResult<()>;

    /// Runs `OP_STATE`, which sets the frame, think function and next think time of `self`.
    fn state(&self, world: &mut World, frame: f32, think: QcFunction) -> anyhow::Result<()> {
        let _ = (world, frame, think);
        anyhow::bail!("`OP_STATE` isn't supported by this storage")
    }
}

impl dyn QcStorage {
    /// This storage as a `T`, if it is one.
    pub fn downcast_ref<T: QcStorage>(&self) -> Option<&T> {
        (self as &dyn Any).downcast_ref()
    }
}

/// The storage of a VM, on its worldspawn. It must be there when the VM is loaded.
#[derive(Component, Clone)]
pub struct QcStorageComponent(pub Arc<dyn QcStorage>);

impl QcStorageComponent {
    /// Wraps `storage`.
    pub fn new(storage: impl QcStorage) -> Self {
        Self(Arc::new(storage))
    }
}

impl fmt::Debug for QcStorageComponent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("QcStorageComponent").finish_non_exhaustive()
    }
}

/// A field or global defined by a `progs.dat`, as accessed at some offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutEntry {
    /// The name of the field or global (lossily converted to UTF-8).
    pub name: Arc<str>,
    /// The offset of the field or global (for components of a vector, the offset of the vector).
    pub offset: u16,
    /// The type of the field or global.
    pub type_: Type,
    /// For an access to a component of a vector, which component.
    pub component: Option<VectorField>,
}

impl LayoutEntry {
    /// The type of the value at this offset: a float for components of vectors, and otherwise
    /// the type of the field or global.
    pub fn value_type(&self) -> Type {
        match self.component {
            Some(_) => Type::Float,
            None => self.type_,
        }
    }
}

/// A global that the host stores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostGlobal {
    /// The name of the global.
    pub name: Arc<str>,
    /// Its offset in the `progs.dat`.
    pub offset: u16,
    /// Its type.
    pub type_: Type,
}

/// For each offset, the field or global accessed there as a scalar and as a vector.
type ByOffset = Box<[[Option<LayoutEntry>; 2]]>;

/// The fields and globals of a `progs.dat`, by offset, for [`QcStorage::bind`].
#[derive(Debug)]
pub struct QcLayout {
    /// By offset: as accessed as a scalar, and as a vector.
    fields: ByOffset,
    globals: ByOffset,
    field_defs: Vec<LayoutEntry>,
    global_defs: Vec<LayoutEntry>,
    host_globals: Vec<HostGlobal>,
    worldspawn: Entity,
}

/// Lays out `defs` by offset.
fn layout<'a>(
    defs: impl IntoIterator<Item = (&'a qcvm::QcString, u16, qcvm::VmType)>,
) -> (ByOffset, Vec<LayoutEntry>) {
    let mut entries = Vec::new();
    let mut by_offset: Vec<[Option<LayoutEntry>; 2]> = Vec::new();
    let mut put = |offset: u16, slot: usize, entry: LayoutEntry| {
        let index = usize::from(offset);
        if by_offset.len() <= index {
            by_offset.resize(index + 1, [None, None]);
        }
        by_offset[index][slot] = Some(entry);
    };

    let mut vectors = Vec::new();
    for (name, offset, type_) in defs {
        let Ok(type_) = Type::try_from(type_) else {
            continue;
        };
        let entry = LayoutEntry {
            name: name.to_string_lossy().unwrap_or_default().into(),
            offset,
            type_,
            component: None,
        };
        entries.push(entry.clone());
        if type_ == Type::Vector {
            vectors.push(entry);
        } else {
            put(offset, 0, entry);
        }
    }

    // Vectors go last, so that their components (rather than `qcc`'s `_x` etc. floats) describe
    // the scalars they cover.
    for entry in vectors {
        for (i, component) in VectorField::FIELDS.iter().enumerate() {
            put(
                entry.offset + i as u16,
                0,
                LayoutEntry {
                    component: Some(*component),
                    ..entry.clone()
                },
            );
        }
        put(entry.offset, 1, entry);
    }

    (by_offset.into(), entries)
}

impl QcLayout {
    /// The layout of `vm`, compiled against `defs`, with the host also storing the globals named
    /// `host_globals` (which are marked as host globals in `vm`), for the VM on `worldspawn`.
    pub(crate) fn new(
        vm: &mut qcvm::QcVm,
        defs: &dyn QcDefs,
        host_globals: &[&str],
        worldspawn: Entity,
    ) -> Self {
        let (fields, field_defs) = layout(
            vm.field_defs()
                .iter()
                .map(|def| (&def.name, def.offset, def.type_)),
        );
        let (globals, global_defs) = layout(
            vm.global_defs()
                .iter()
                .map(|def| (&def.name, def.offset, def.type_)),
        );

        let mut out_host_globals: Vec<HostGlobal> = defs
            .globals()
            .into_iter()
            .map(|info| HostGlobal {
                name: info.name.into(),
                offset: info.offset,
                type_: info.type_,
            })
            .collect();

        let mut extra = Vec::new();
        for entry in &global_defs {
            if !host_globals.contains(&&*entry.name) || defs.global_by_name(&entry.name).is_some()
            {
                continue;
            }
            let width = if entry.type_ == Type::Vector { 3 } else { 1 };
            extra.extend((0..width).map(|i| entry.offset + i));
            out_host_globals.push(HostGlobal {
                name: entry.name.clone(),
                offset: entry.offset,
                type_: entry.type_,
            });
        }
        vm.add_host_globals(extra);

        Self {
            fields,
            globals,
            field_defs,
            global_defs,
            host_globals: out_host_globals,
            worldspawn,
        }
    }

    /// The worldspawn of the VM, which QuakeC calls `world`.
    pub fn worldspawn(&self) -> Entity {
        self.worldspawn
    }

    /// The entity that a QuakeC entity reference refers to (worldspawn for `world`), e.g. to
    /// store an entity value from [`QcStorage::set_field`].
    pub fn entity(&self, entity: EntityRef) -> Entity {
        entity
            .map(|bits| Entity::from_bits(bits.get()))
            .unwrap_or(self.worldspawn)
    }

    /// The QuakeC entity reference to `entity` (`world` for worldspawn), e.g. to return an entity
    /// value from [`QcStorage::get_field`].
    pub fn entity_ref(&self, entity: Entity) -> EntityRef {
        if entity == self.worldspawn {
            None
        } else {
            Some(std::num::NonZero::new(entity.to_bits()).expect(
                "entities with all-zero bits can't be passed to QuakeC, as that is `world`",
            ))
        }
    }

    fn get(table: &[[Option<LayoutEntry>; 2]], offset: u16, ty: Type) -> Option<&LayoutEntry> {
        let [scalar, vector] = table.get(usize::from(offset))?;
        match ty {
            Type::Vector => vector.as_ref(),
            _ => scalar.as_ref(),
        }
    }

    /// The entity field at `offset`, accessed as `ty`.
    pub fn field(&self, offset: u16, ty: Type) -> Option<&LayoutEntry> {
        Self::get(&self.fields, offset, ty)
    }

    /// The global at `offset`, accessed as `ty`.
    pub fn global(&self, offset: u16, ty: Type) -> Option<&LayoutEntry> {
        Self::get(&self.globals, offset, ty)
    }

    /// One more than the highest offset of a scalar of an entity field.
    pub fn field_offsets(&self) -> usize {
        self.fields.len()
    }

    /// One more than the highest offset of a scalar of a global.
    pub fn global_offsets(&self) -> usize {
        self.globals.len()
    }

    /// Every entity field the `progs.dat` defines, in its order.
    pub fn field_defs(&self) -> &[LayoutEntry] {
        &self.field_defs
    }

    /// Every global the `progs.dat` defines, in its order.
    pub fn global_defs(&self) -> &[LayoutEntry] {
        &self.global_defs
    }

    /// The globals that the host stores: those of the defs and the host globals of the
    /// [`QcVmConfig`](crate::QcVmConfig) that the `progs.dat` defines.
    pub fn host_globals(&self) -> &[HostGlobal] {
        &self.host_globals
    }
}
