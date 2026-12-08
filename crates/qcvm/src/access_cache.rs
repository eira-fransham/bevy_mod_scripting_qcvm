//! Caches the host's entity fields and globals while QuakeC runs, and defers stores to them until
//! host code next runs (see [`VmOptions::cache_host_access`]).
//!
//! The cache is a [`CachingContext`] put in front of the host's context for each call into
//! QuakeC (see [`with_access_cache`]). Before a builtin runs, [`host_context`] flushes it and
//! hands the builtin the host's own context. `OP_STATE` flushes too, as does the end of the call.
//!
//! This relies on the host's fields and globals behaving like memory: getting or setting one only
//! reads or writes that field of the addressed entity (or that global), and a stored value reads
//! back unchanged. That is only needed for correctness: the cache holds values, never pointers
//! into the host, so a host that breaks it gets wrong values but nothing unsound.
//!
//! [`VmOptions::cache_host_access`]: crate::VmOptions::cache_host_access

use std::{any::Any, cell::RefCell, sync::Arc};

use glam::Vec3;

use crate::{
    BuiltinDef, EntityRef, EntityTypeDef, HashMap, Type, Value, VectorField,
    progs::{VmScalarType, VmType},
    userdata::{AddrError, ErasedContext, ErasedFunction},
};

/// An entity and the offset of one of its scalars (a scalar field, or one component of a vector
/// field), as given by [`ScalarFieldDef::offset`](crate::entity::ScalarFieldDef::offset).
type FieldKey = (EntityRef, u16);

#[derive(Debug)]
struct Entry {
    value: Value,
    /// Whether this was stored by QuakeC and not yet given to the host.
    dirty: bool,
}

/// The cached scalars. Vectors are stored as their three components, so that a vector and its
/// `_x` etc. aliases share entries.
#[derive(Debug, Default)]
struct Maps {
    fields: HashMap<FieldKey, Entry>,
    globals: HashMap<u16, Entry>,
    /// The fields with dirty entries, in the order they were first stored.
    dirty_fields: Vec<FieldKey>,
    /// The globals with dirty entries, in the order they were first stored.
    dirty_globals: Vec<u16>,
}

impl Maps {
    fn clear(&mut self) {
        self.fields.clear();
        self.globals.clear();
        self.dirty_fields.clear();
        self.dirty_globals.clear();
    }

    fn store_field(&mut self, key: FieldKey, value: Value) {
        match self.fields.get_mut(&key) {
            Some(entry) => {
                if !entry.dirty {
                    self.dirty_fields.push(key);
                }
                *entry = Entry { value, dirty: true };
            }
            None => {
                self.dirty_fields.push(key);
                self.fields.insert(key, Entry { value, dirty: true });
            }
        }
    }

    fn store_global(&mut self, addr: u16, value: Value) {
        match self.globals.get_mut(&addr) {
            Some(entry) => {
                if !entry.dirty {
                    self.dirty_globals.push(addr);
                }
                *entry = Entry { value, dirty: true };
            }
            None => {
                self.dirty_globals.push(addr);
                self.globals.insert(addr, Entry { value, dirty: true });
            }
        }
    }

    /// The vector made of the cached floats at `keys`, if all three are cached.
    fn vector<K: std::hash::Hash + Eq>(map: &HashMap<K, Entry>, keys: [K; 3]) -> Option<Vec3> {
        let [x, y, z] = keys.map(|key| match map.get(&key) {
            Some(Entry {
                value: Value::Float(f),
                ..
            }) => Some(*f),
            _ => None,
        });
        Some(Vec3::new(x?, y?, z?))
    }
}

/// Runs `run` with a [`CachingContext`] in front of `context` if `enabled`, then flushes it.
///
/// Stores are flushed even if `run` fails, so that the host sees the same stores as it would
/// without the cache.
pub(crate) fn with_access_cache<O>(
    enabled: bool,
    context: &mut dyn ErasedContext,
    entity_def: &EntityTypeDef,
    run: impl FnOnce(&mut dyn ErasedContext) -> anyhow::Result<O>,
) -> anyhow::Result<O> {
    if !enabled {
        return run(context);
    }

    thread_local! {
        static POOL: RefCell<Vec<Maps>> = const { RefCell::new(Vec::new()) };
    }

    let mut cache = CachingContext {
        inner: context,
        maps: RefCell::new(POOL.with_borrow_mut(Vec::pop).unwrap_or_default()),
        entity_def: entity_def.clone(),
    };
    let result = run(&mut cache);
    let flushed = cache.flush();

    let mut maps = cache.maps.into_inner();
    maps.clear();
    POOL.with_borrow_mut(|pool| pool.push(maps));

    match (result, flushed) {
        (Ok(out), Ok(())) => Ok(out),
        (Err(error), Ok(())) => Err(error),
        (Ok(_), Err(flush_error)) => Err(flush_error),
        (Err(error), Err(flush_error)) => {
            Err(error.context(format!("then failed to flush stores: {flush_error:#}")))
        }
    }
}

/// The context to give a builtin: if `context` is a [`CachingContext`], its stores are flushed,
/// its cache is cleared (as the builtin may change anything) and the host's own context is
/// returned. Otherwise, `context` itself.
pub(crate) fn host_context(
    context: &mut dyn ErasedContext,
) -> anyhow::Result<&mut dyn ErasedContext> {
    if !(&*context as &dyn Any).is::<CachingContext>() {
        return Ok(context);
    }

    let cache = (context as &mut dyn Any)
        .downcast_mut::<CachingContext>()
        .expect("checked above");
    cache.flush()?;
    Ok(cache.inner_mut())
}

/// A context that caches the fields and globals of the context it wraps, see the module
/// documentation.
pub(crate) struct CachingContext {
    /// The host's context.
    ///
    /// This is a pointer rather than a reference so that `CachingContext` is `'static`, as
    /// [`ErasedContext`] requires. It is only created by [`with_access_cache`], which borrows the
    /// host's context mutably for as long as the `CachingContext` lives, and only ever lends it
    /// out by reference. So this is always valid, and nothing else uses the host's context while
    /// this does.
    inner: *mut dyn ErasedContext,
    maps: RefCell<Maps>,
    entity_def: EntityTypeDef,
}

impl CachingContext {
    fn inner(&self) -> &dyn ErasedContext {
        // SAFETY: see `CachingContext::inner`.
        unsafe { &*self.inner }
    }

    fn inner_mut(&mut self) -> &mut dyn ErasedContext {
        // SAFETY: see `CachingContext::inner`.
        unsafe { &mut *self.inner }
    }

    /// Gives every dirty entry to the host, then empties the cache.
    fn flush(&mut self) -> anyhow::Result<()> {
        let mut maps = std::mem::take(self.maps.get_mut());
        let result = self.flush_maps(&mut maps);
        maps.clear();
        *self.maps.get_mut() = maps;
        result
    }

    fn flush_maps(&mut self, maps: &mut Maps) -> anyhow::Result<()> {
        let entity_def = self.entity_def.clone();

        for i in 0..maps.dirty_fields.len() {
            let key @ (entity, offset) = maps.dirty_fields[i];
            if !maps.fields.get(&key).is_some_and(|entry| entry.dirty) {
                continue;
            }

            // Store a vector as a whole if all of its components were stored.
            if let Some(scalar) = entity_def.get(offset)
                && scalar.is_vector_component()
            {
                let base = scalar.def.offset;
                let keys = [0, 1, 2].map(|i| (entity, base + i));
                let all_dirty = keys
                    .iter()
                    .all(|key| maps.fields.get(key).is_some_and(|entry| entry.dirty));
                if all_dirty && let Some(vector) = Maps::vector(&maps.fields, keys) {
                    for key in &keys {
                        if let Some(entry) = maps.fields.get_mut(key) {
                            entry.dirty = false;
                        }
                    }
                    self.inner_mut()
                        .dyn_entity_set(entity, base, Value::Vector(vector), &entity_def)
                        .map_err(|e| field_store_error(e, &entity_def, base))?;
                    continue;
                }
            }

            let entry = maps.fields.get_mut(&key).expect("checked above");
            entry.dirty = false;
            let value = entry.value.clone();
            self.inner_mut()
                .dyn_entity_set(entity, offset, value, &entity_def)
                .map_err(|e| field_store_error(e, &entity_def, offset))?;
        }

        for i in 0..maps.dirty_globals.len() {
            let addr = maps.dirty_globals[i];
            let Some(entry) = maps.globals.get_mut(&addr).filter(|entry| entry.dirty) else {
                continue;
            };
            entry.dirty = false;
            let value = entry.value.clone();
            self.inner_mut()
                .dyn_set_global(addr, value)
                .map_err(|e| match e {
                    AddrError::OutOfRange => anyhow::format_err!("No host global at {addr}"),
                    AddrError::Other { error } => error,
                })
                .map_err(|e| e.context(format!("in deferred store to global {addr}")))?;
        }

        Ok(())
    }

    /// Flushes the dirty entries among the fields at `keys`, before reading them from the host.
    fn flush_fields(&self, keys: &[FieldKey]) -> Result<(), AddrError<anyhow::Error>> {
        for &key @ (entity, offset) in keys {
            let value = {
                let mut maps = self.maps.borrow_mut();
                match maps.fields.get_mut(&key) {
                    Some(entry) if entry.dirty => {
                        entry.dirty = false;
                        entry.value.clone()
                    }
                    _ => continue,
                }
            };
            // SAFETY: see `CachingContext::inner`. The host's context is only used here, and
            // nothing else of `self` is borrowed while it runs.
            let inner = unsafe { &mut *self.inner };
            inner.dyn_entity_set(entity, offset, value, &self.entity_def)?;
        }
        Ok(())
    }

    /// Flushes the dirty entries among the globals at `addrs`, before reading them from the host.
    fn flush_globals(&self, addrs: &[u16]) -> Result<(), AddrError<anyhow::Error>> {
        for &addr in addrs {
            let value = {
                let mut maps = self.maps.borrow_mut();
                match maps.globals.get_mut(&addr) {
                    Some(entry) if entry.dirty => {
                        entry.dirty = false;
                        entry.value.clone()
                    }
                    _ => continue,
                }
            };
            // SAFETY: as in `CachingContext::flush_fields`.
            let inner = unsafe { &mut *self.inner };
            inner.dyn_set_global(addr, value)?;
        }
        Ok(())
    }

    /// Flushes and empties the cache, before a store that bypasses it.
    fn flush_all(&mut self) -> Result<(), AddrError<anyhow::Error>> {
        self.flush().map_err(|error| AddrError::Other { error })
    }
}

fn field_store_error(
    error: AddrError<anyhow::Error>,
    entity_def: &EntityTypeDef,
    offset: u16,
) -> anyhow::Error {
    let name = entity_def
        .get(offset)
        .and_then(|scalar| {
            scalar
                .def
                .name
                .to_string_lossy()
                .map(|name| name.into_owned())
        })
        .unwrap_or_else(|| format!("#{offset}"));
    let error = match error {
        AddrError::OutOfRange => anyhow::format_err!("No entity field at offset {offset}"),
        AddrError::Other { error } => error,
    };
    error.context(format!("in deferred store to field {name}"))
}

/// The scalar offset at `offset` and its type, if a field is defined there.
fn field_slot(entity_def: &EntityTypeDef, offset: u16) -> Option<(u16, VmScalarType)> {
    let scalar = entity_def.get(offset)?;
    Some((scalar.offset(), scalar.type_))
}

/// `offset`, if a vector field starts there.
fn vector_field(entity_def: &EntityTypeDef, offset: u16) -> Option<u16> {
    let scalar = entity_def.get(offset)?;
    (scalar.def.type_ == VmType::Vector && scalar.field == VectorField::XOrScalar)
        .then_some(scalar.def.offset)
}

/// Whether `value` can be stored in a scalar of type `ty` as it is.
fn is_scalar_of(value: &Value, ty: VmScalarType) -> bool {
    matches!(
        (ty, value),
        (VmScalarType::Float, Value::Float(_))
            | (VmScalarType::String, Value::String(_))
            | (VmScalarType::Entity, Value::Entity(_))
            | (VmScalarType::Function, Value::Function(_))
            | (VmScalarType::FieldRef, Value::Field(_))
    )
}

/// Whether `value` can be stored in a host global of type `ty` as it is.
fn is_global_of(value: &Value, ty: Type) -> bool {
    match value {
        // The components of vector globals are floats.
        Value::Float(_) => matches!(ty, Type::Float | Type::Vector),
        Value::Void | Value::Vector(_) => false,
        other => other.type_() == ty,
    }
}

impl ErasedContext for CachingContext {
    fn dyn_builtin(&self, def: &BuiltinDef) -> anyhow::Result<Arc<dyn ErasedFunction>> {
        self.inner().dyn_builtin(def)
    }

    fn dyn_state(&mut self, frame: f32, think_fn: Value) -> anyhow::Result<()> {
        // `OP_STATE` stores fields itself, so it has to see QuakeC's stores, and QuakeC has to
        // see its.
        self.flush()?;
        self.inner_mut().dyn_state(frame, think_fn)
    }

    fn dyn_entity_get(
        &self,
        entity: EntityRef,
        field: u16,
        ty: Type,
        entity_def: &EntityTypeDef,
    ) -> Result<Value, AddrError<anyhow::Error>> {
        if ty == Type::Vector {
            let Some(base) = vector_field(entity_def, field) else {
                return self.inner().dyn_entity_get(entity, field, ty, entity_def);
            };
            let keys = [0, 1, 2].map(|i| (entity, base + i));
            if let Some(vector) = Maps::vector(&self.maps.borrow().fields, keys) {
                return Ok(Value::Vector(vector));
            }

            self.flush_fields(&keys)?;
            let value = self.inner().dyn_entity_get(entity, field, ty, entity_def)?;
            if let Value::Vector(vector) = value {
                let mut maps = self.maps.borrow_mut();
                for (key, f) in keys.into_iter().zip(vector.to_array()) {
                    maps.fields.insert(
                        key,
                        Entry {
                            value: Value::Float(f),
                            dirty: false,
                        },
                    );
                }
            }
            return Ok(value);
        }

        let Some((slot, slot_ty)) = field_slot(entity_def, field).filter(|_| ty == Type::AnyScalar)
        else {
            return self.inner().dyn_entity_get(entity, field, ty, entity_def);
        };
        let key = (entity, slot);
        if let Some(entry) = self.maps.borrow().fields.get(&key) {
            return Ok(entry.value.clone());
        }

        let value = self.inner().dyn_entity_get(entity, field, ty, entity_def)?;
        if is_scalar_of(&value, slot_ty) {
            self.maps.borrow_mut().fields.insert(
                key,
                Entry {
                    value: value.clone(),
                    dirty: false,
                },
            );
        }
        Ok(value)
    }

    fn dyn_entity_set(
        &mut self,
        entity: EntityRef,
        field: u16,
        value: Value,
        entity_def: &EntityTypeDef,
    ) -> Result<(), AddrError<anyhow::Error>> {
        match &value {
            Value::Vector(vector) => {
                if let Some(base) = vector_field(entity_def, field) {
                    let maps = self.maps.get_mut();
                    for (i, f) in vector.to_array().into_iter().enumerate() {
                        maps.store_field((entity, base + i as u16), Value::Float(f));
                    }
                    return Ok(());
                }
            }
            scalar => {
                if let Some((slot, slot_ty)) = field_slot(entity_def, field)
                    && is_scalar_of(scalar, slot_ty)
                {
                    self.maps.get_mut().store_field((entity, slot), value);
                    return Ok(());
                }
            }
        }

        // The host decides what this stores (e.g. `void` is the zero of the field's type), so it
        // is stored now, after everything stored before it.
        self.flush_all()?;
        self.inner_mut()
            .dyn_entity_set(entity, field, value, entity_def)
    }

    fn dyn_global(&self, def: u16, ty: Type) -> Result<Value, AddrError<anyhow::Error>> {
        match ty {
            Type::Vector => {
                let addrs = [def, def + 1, def + 2];
                if let Some(vector) = Maps::vector(&self.maps.borrow().globals, addrs) {
                    return Ok(Value::Vector(vector));
                }

                self.flush_globals(&addrs)?;
                let value = self.inner().dyn_global(def, ty)?;
                if let Value::Vector(vector) = value {
                    let mut maps = self.maps.borrow_mut();
                    for (addr, f) in addrs.into_iter().zip(vector.to_array()) {
                        maps.globals.insert(
                            addr,
                            Entry {
                                value: Value::Float(f),
                                dirty: false,
                            },
                        );
                    }
                }
                Ok(value)
            }
            Type::AnyScalar => {
                if let Some(entry) = self.maps.borrow().globals.get(&def) {
                    return Ok(entry.value.clone());
                }

                let value = self.inner().dyn_global(def, ty)?;
                if !matches!(value, Value::Vector(_)) {
                    self.maps.borrow_mut().globals.insert(
                        def,
                        Entry {
                            value: value.clone(),
                            dirty: false,
                        },
                    );
                }
                Ok(value)
            }
            _ => {
                self.flush_globals(&[def])?;
                self.inner().dyn_global(def, ty)
            }
        }
    }

    fn dyn_set_global(&mut self, def: u16, value: Value) -> Result<(), AddrError<anyhow::Error>> {
        // A store is only deferred if the host provides the global, as otherwise the VM stores
        // it itself (see `host::set_scalar`), which it needs to know now.
        match &value {
            Value::Vector(vector) => {
                let addrs = [def, def + 1, def + 2];
                let provided = addrs
                    .iter()
                    .all(|&addr| self.inner().dyn_global_type(addr).is_some());
                if provided {
                    let maps = self.maps.get_mut();
                    for (addr, f) in addrs.into_iter().zip(vector.to_array()) {
                        maps.store_global(addr, Value::Float(f));
                    }
                    return Ok(());
                }
            }
            scalar => {
                if self
                    .inner()
                    .dyn_global_type(def)
                    .is_some_and(|ty| is_global_of(scalar, ty))
                {
                    self.maps.get_mut().store_global(def, value);
                    return Ok(());
                }
            }
        }

        self.flush_all()?;
        self.inner_mut().dyn_set_global(def, value)
    }

    fn dyn_global_type(&self, def: u16) -> Option<Type> {
        self.inner().dyn_global_type(def)
    }
}
