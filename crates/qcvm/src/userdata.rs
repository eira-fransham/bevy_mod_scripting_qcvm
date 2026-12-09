//! Types and traits related to host bindings for the QuakeC runtime.

use std::{
    any::Any,
    fmt,
    ops::{Deref, DerefMut},
    sync::Arc,
};

use anyhow::bail;
use arrayvec::ArrayVec;
use snafu::Snafu;

use crate::{
    Address, BuiltinDef, EntityRef, EntityTypeDef, ErasedEntityHandle, FieldDef, FunctionRef,
    MAX_ARGS, QcMemory, QcParams, QcString, ReturnValue, Type, Value, VectorField, VmType,
    function_args,
    progs::{
        StringRef, StringTable, VmScalar,
        functions::{FunctionRegistry, QcFunctionRef},
    },
    scalar_to_value,
};

type ErasedAddr = u16;

/// The global address type of context `C`.
pub type GlobalAddrOf<C> = <C as Context>::GlobalAddr;

/// The field address type of the context of entity handle `E`.
pub type FieldAddrOf<E> = <<E as EntityHandle>::Context as Context>::FieldAddr;

/// An error when getting/setting an address
#[derive(Snafu, Debug, Copy, Clone, PartialEq, Eq)]
pub enum AddrError<E> {
    /// The address does not exist
    OutOfRange,
    /// Another error occurred
    Other {
        /// The underlying error.
        error: E,
    },
}

impl<E> From<E> for AddrError<E> {
    fn from(value: E) -> Self {
        Self::Other { error: value }
    }
}

impl<E> AddrError<E>
where
    E: fmt::Display,
{
    pub(crate) fn into_anyhow(self) -> AddrError<anyhow::Error> {
        {
            match self {
                Self::OutOfRange => AddrError::OutOfRange,
                Self::Other { error: e } => AddrError::Other {
                    error: anyhow::format_err!("{e}"),
                },
            }
        }
    }
}

/// User-provided global context. This is passed in to all functions and entity getters/setters.
pub trait Context {
    /// The type of entity handles.
    // TODO: It might be better to somehow handle this in a way that doesn't require wrapping it in an `Arc`,
    //       as usually entity handles will just be a simple number.
    type Entity: ?Sized + EntityHandle<Context = Self>;
    /// The type of host-provided builtin functions.
    type Function: ?Sized + Function<Context = Self>;
    /// The error that is returned by [`Context::builtin`].
    type Error: std::error::Error;
    /// The globals that the host accesses directly. The VM should be loaded with
    /// [`QcDefs`](crate::QcDefs) that agree with these (e.g. [`AddrDefs`](crate::AddrDefs)).
    type GlobalAddr: Address;
    /// The entity fields that the host accesses directly.
    type FieldAddr: Address;

    /// Given a function definition, get the builtin that it corresponds to (if one exists).
    fn builtin(&self, def: &BuiltinDef) -> Result<Arc<Self::Function>, Self::Error>;

    /// Get a global with the given definition
    fn global(&self, def: GlobalAddrOf<Self>) -> Result<Value, AddrError<Self::Error>>;

    /// Implement the `OP_STATE` opcode.
    ///
    /// This expected behavior is as follows:
    ///
    /// - Set `self.nextthink` to `time + delta_time`, where `delta_time` is the time between
    ///   frames.
    /// - Set `self.frame` to the first argument.
    /// - Set `self.think` to the second argument (a [`Value::Function`]).
    ///
    /// By default, this returns an error.
    fn state(&mut self, _frame: f32, _think_fn: Value) -> anyhow::Result<()> {
        anyhow::bail!("`OP_STATE` not available in this environment")
    }

    /// Set a global with the given definition
    fn set_global(
        &mut self,
        def: GlobalAddrOf<Self>,
        value: Value,
    ) -> Result<(), AddrError<Self::Error>>;
}

/// A type-erased context that can be used for dynamic dispatch.
pub trait ErasedContext {
    /// Dynamic version of [`Context::builtin`].
    fn dyn_builtin(&self, def: &BuiltinDef) -> anyhow::Result<Arc<dyn ErasedFunction>>;

    /// This context as [`Any`], for builtins that downcast the context they are given (see
    /// [`FnCall`]). Contexts that implement [`Context`] are; others are `None` by default.
    fn dyn_as_any_mut(&mut self) -> Option<&mut dyn Any> {
        None
    }

    /// Calls `function`, a builtin returned by [`ErasedContext::dyn_builtin`] (or a host function
    /// that QuakeC got from elsewhere, e.g. a field), with `args`. Return `None` to call it with
    /// [`ErasedFunction::dyn_call`] instead, which is the default.
    ///
    /// This lets a context run its own builtins with its concrete type, e.g. by downcasting
    /// `function` (which is `'static`, unlike the context) to a type of its own. Builtins called
    /// like this can call back into QuakeC by running the VM again, rather than with
    /// [`FnCall::call`].
    ///
    /// This is only called on the host's own context: a builtin that doesn't use the host (see
    /// [`ErasedFunction::dyn_needs_host`]) may be called with [`ErasedFunction::dyn_call`] when
    /// QuakeC's accesses to the host are cached.
    fn dyn_call_builtin(
        &mut self,
        function: &dyn ErasedFunction,
        args: BuiltinArgs<'_>,
    ) -> Option<anyhow::Result<Value>> {
        let _ = (function, args);
        None
    }

    /// Whether this is the access cache's wrapper around the host's context, for
    /// [`crate::access_cache::host_context`]. Only that wrapper overrides this.
    #[doc(hidden)]
    fn dyn_is_access_cache(&self) -> bool {
        false
    }

    /// For the access cache's wrapper (see [`ErasedContext::dyn_is_access_cache`]): flushes it and
    /// returns the host's context.
    #[doc(hidden)]
    fn dyn_flush_access_cache(&mut self) -> anyhow::Result<&mut dyn ErasedContext> {
        anyhow::bail!("Not the access cache")
    }

    /// Dynamic version of [`Context::state`].
    fn dyn_state(&mut self, _frame: f32, _think_fn: Value) -> anyhow::Result<()> {
        anyhow::bail!("`OP_STATE` not available in this environment")
    }

    /// Dynamic version of `<Context::Entity as EntityHandle>::get`.
    ///
    /// `entity_def` is used to look up fields that aren't known to the host's field address type
    /// (i.e. those defined by the `progs.dat` rather than `progdefs.h`).
    fn dyn_entity_get(
        &self,
        erased_ent: EntityRef,
        field: ErasedAddr,
        ty: Type,
        entity_def: &EntityTypeDef,
    ) -> anyhow::Result<Value, AddrError<anyhow::Error>>;

    /// Dynamic version of `<Context::Entity as EntityHandle>::set`. See
    /// [`ErasedContext::dyn_entity_get`].
    fn dyn_entity_set(
        &mut self,
        erased_ent: EntityRef,
        field: ErasedAddr,
        value: Value,
        entity_def: &EntityTypeDef,
    ) -> anyhow::Result<(), AddrError<anyhow::Error>>;

    /// Dynamic version of [`Context::global`]
    fn dyn_global(&self, def: ErasedAddr, ty: Type) -> Result<Value, AddrError<anyhow::Error>>;

    /// Dynamic version of [`Context::set_global`]
    fn dyn_set_global(
        &mut self,
        def: ErasedAddr,
        value: Value,
    ) -> Result<(), AddrError<anyhow::Error>>;

    /// The type of the host global at `def`, if there is one. This is the global that an untyped
    /// value would be stored to by [`ErasedContext::dyn_set_global`].
    fn dyn_global_type(&self, def: ErasedAddr) -> Option<Type>;
}

impl fmt::Debug for &'_ mut dyn ErasedContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        <&dyn ErasedContext>::fmt(&&**self, f)
    }
}

impl fmt::Debug for &'_ dyn ErasedContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "..")
    }
}

/// Finds the dynamic field (see [`EntityHandle::get_dynamic`]) to use for an access of type `ty`
/// at `offset`, i.e. a field defined by the `progs.dat` rather than the host's defs.
///
/// Returns the field and, for an access to a single component of a vector field, the component.
pub fn dynamic_field(
    entity_def: &EntityTypeDef,
    offset: ErasedAddr,
    ty: Type,
) -> Option<(&FieldDef, Option<VectorField>)> {
    let scalar = entity_def.get(offset)?;
    match (ty, scalar.def.type_) {
        // A whole vector.
        (Type::Vector, VmType::Vector) if scalar.field == VectorField::XOrScalar => {
            Some((&scalar.def, None))
        }
        (Type::Vector, _) => None,
        // A component of a vector.
        (_, VmType::Vector) => Some((&scalar.def, Some(scalar.field))),
        // A scalar.
        _ => Some((&scalar.def, None)),
    }
}

/// The type of the value at a dynamic field returned by [`dynamic_field`].
pub fn dynamic_field_type(def: &FieldDef, component: Option<VectorField>) -> Type {
    match component {
        Some(_) => Type::Float,
        None => Type::try_from(def.type_).unwrap_or_default(),
    }
}

impl<T> ErasedContext for T
where
    T: Any + Context,
    T::Function: Sized + ErasedFunction,
{
    fn dyn_builtin(&self, def: &BuiltinDef) -> anyhow::Result<Arc<dyn ErasedFunction>> {
        Ok(self.builtin(def).map_err(|e| anyhow::format_err!("{e}"))? as Arc<dyn ErasedFunction>)
    }

    fn dyn_as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }

    fn dyn_state(&mut self, frame: f32, think_fn: Value) -> anyhow::Result<()> {
        self.state(frame, think_fn)
    }

    fn dyn_entity_get(
        &self,
        erased_ent: EntityRef,
        field: ErasedAddr,
        ty: Type,
        entity_def: &EntityTypeDef,
    ) -> anyhow::Result<Value, AddrError<anyhow::Error>> {
        let result =
            <T::Entity as EntityHandle>::from_erased(erased_ent, |ent| {
                match <FieldAddrOf<T::Entity> as Address>::from_u16_typed(field, ty) {
                    Some(field_addr) => ent.get(self, field_addr),
                    None => match dynamic_field(entity_def, field, ty) {
                        Some((def, component)) => ent.get_dynamic(self, def, component),
                        None => Err(AddrError::OutOfRange),
                    },
                }
            })
            .map_err(|e| anyhow::format_err!("{e}"))?;

        result.map_err(|e| match e {
            AddrError::OutOfRange => AddrError::OutOfRange,
            AddrError::Other { error } => AddrError::Other {
                error: anyhow::format_err!("{error}"),
            },
        })
    }

    fn dyn_entity_set(
        &mut self,
        erased_ent: EntityRef,
        field: ErasedAddr,
        value: Value,
        entity_def: &EntityTypeDef,
    ) -> Result<(), AddrError<anyhow::Error>> {
        // `void` is the zero value of whatever it is stored into.
        let lookup_ty = match value.type_() {
            Type::Void => Type::AnyScalar,
            ty => ty,
        };

        let result =
            <T::Entity as EntityHandle>::from_erased(erased_ent, |ent| {
                match <FieldAddrOf<T::Entity> as Address>::from_u16_typed(field, lookup_ty) {
                    Some(field_addr) => {
                        let value = value.or_zero(field_addr.type_());
                        ent.set(self, field_addr, value)
                    }
                    None => match dynamic_field(entity_def, field, lookup_ty) {
                        Some((def, component)) => {
                            let value = value.or_zero(dynamic_field_type(def, component));
                            ent.set_dynamic(self, def, component, value)
                        }
                        None => Err(AddrError::OutOfRange),
                    },
                }
            })
            .map_err(|e| anyhow::format_err!("{e}"))?;

        result.map_err(|e| match e {
            AddrError::OutOfRange => AddrError::OutOfRange,
            AddrError::Other { error } => AddrError::Other {
                error: anyhow::format_err!("{error}"),
            },
        })
    }

    fn dyn_global(&self, def: ErasedAddr, ty: Type) -> Result<Value, AddrError<anyhow::Error>> {
        self.global(GlobalAddrOf::<T>::from_u16_typed(def, ty).ok_or(AddrError::OutOfRange)?)
            .map_err(AddrError::into_anyhow)
    }

    fn dyn_set_global(
        &mut self,
        def: ErasedAddr,
        value: Value,
    ) -> Result<(), AddrError<anyhow::Error>> {
        let lookup_ty = match value.type_() {
            Type::Void => Type::AnyScalar,
            ty => ty,
        };
        let addr =
            GlobalAddrOf::<T>::from_u16_typed(def, lookup_ty).ok_or(AddrError::OutOfRange)?;
        let value = value.or_zero(addr.type_());

        self.set_global(addr, value).map_err(AddrError::into_anyhow)
    }

    fn dyn_global_type(&self, def: ErasedAddr) -> Option<Type> {
        GlobalAddrOf::<T>::from_u16_typed(def, Type::AnyScalar).map(|addr| addr.type_())
    }
}

/// The type of values that can be used in the QuakeC runtime.
///
/// > *TODO*: Implement proper userdata support.
pub trait QcType: fmt::Debug {
    /// The QuakeC type of this value.
    fn type_(&self) -> Type;
    /// Whether this value should be considered null.
    fn is_null(&self) -> bool;
}

/// A dynamic form of [`PartialEq`] that can be used in type-erased contexts.
pub trait DynEq: Any {
    /// Dynamic version of [`PartialEq::eq`].
    fn dyn_eq(&self, other: &dyn Any) -> bool;
    /// Dynamic version of [`PartialEq::ne`].
    fn dyn_ne(&self, other: &dyn Any) -> bool {
        !self.dyn_eq(other)
    }
}

impl<T> DynEq for T
where
    T: PartialEq + Any,
{
    fn dyn_eq(&self, other: &dyn Any) -> bool {
        other.downcast_ref().is_some_and(|other| self == other)
    }

    fn dyn_ne(&self, other: &dyn Any) -> bool {
        // Values of different types are never equal.
        other.downcast_ref().is_none_or(|other| self != other)
    }
}

/// A handle to a host entity. This should _not_ be the type that stores the actual entity
/// data. All values in `qcvm` are immutable, the only mutable state is the context. This
/// should be implemented for a handle to an entity, with the entity data itself being stored
/// in the context.
pub trait EntityHandle: QcType {
    /// The global context that holds the entity data.
    type Context: ?Sized + Context<Entity = Self>;
    /// The error returned from this
    type Error: std::error::Error;
    /// Convert from an opaque handle to a reference to this type (must be a reference in order to allow unsized handles)
    fn from_erased<F, O>(erased: EntityRef, callback: F) -> Result<O, Self::Error>
    where
        F: FnOnce(&Self) -> O,
    {
        Self::from_erased_mut(erased, |this| callback(&*this))
    }

    /// Convert from an opaque handle to a mutable reference to this type (must be a reference in order to allow unsized handles)
    fn from_erased_mut<F, O>(erased: EntityRef, callback: F) -> Result<O, Self::Error>
    where
        F: FnOnce(&mut Self) -> O;

    /// Convert this type to an opaque handle
    fn to_erased(&self) -> EntityRef;

    /// Get a field given this handle and reference to the context.
    fn get(
        &self,
        context: &Self::Context,
        field: FieldAddrOf<Self>,
    ) -> Result<Value, AddrError<Self::Error>>;

    /// Set a field given this handle and a mutable reference to the context.
    fn set(
        &self,
        context: &mut Self::Context,
        field: FieldAddrOf<Self>,
        value: Value,
    ) -> Result<(), AddrError<Self::Error>>;

    /// Get a field that isn't one of the context's [`Context::FieldAddr`], i.e. one defined by the
    /// `progs.dat` itself. `component` is `Some` to get a single component of a vector field.
    ///
    /// By default, this returns [`AddrError::OutOfRange`].
    fn get_dynamic(
        &self,
        _context: &Self::Context,
        _def: &FieldDef,
        _component: Option<VectorField>,
    ) -> Result<Value, AddrError<Self::Error>> {
        Err(AddrError::OutOfRange)
    }

    /// Set a field that isn't one of the context's [`Context::FieldAddr`], see [`EntityHandle::get_dynamic`].
    ///
    /// By default, this returns [`AddrError::OutOfRange`].
    fn set_dynamic(
        &self,
        _context: &mut Self::Context,
        _def: &FieldDef,
        _component: Option<VectorField>,
        _value: Value,
    ) -> Result<(), AddrError<Self::Error>> {
        Err(AddrError::OutOfRange)
    }
}

/// A function callable from QuakeC code. This may call further internal functions, and is
/// passed a configurable context type.
pub trait Function: QcType {
    /// The user-provided context.
    type Context: ?Sized + Context<Function = Self>;
    /// The error returned by the methods in this trait.
    type Error: std::error::Error;

    /// Get the signature of the function. Note that only this number of arguments will
    /// be passed to the function.
    ///
    /// > TODO: It may be useful to annotate the return type, too.
    fn signature(&self) -> Result<ArrayVec<Type, MAX_ARGS>, Self::Error>;

    /// Call the function.
    fn call(&self, context: FnCall<'_, Self::Context>) -> Result<Value, Self::Error>;
}

/// Calls back into QuakeC from a builtin (see [`FnCall::call`]), implemented by each backend.
pub(crate) trait Reentry {
    /// Runs the QuakeC function `function` with the arguments `args`, in a frame named `name`.
    ///
    /// Argument slots that `args` doesn't provide (i.e. that return `None`) are read from the
    /// global parameter slots, like any other call from the host.
    fn call_qc(
        &mut self,
        context: &mut dyn ErasedContext,
        name: &QcString,
        function: QcFunctionRef<'_>,
        args: &dyn QcMemory<Scalar = Option<VmScalar>>,
    ) -> anyhow::Result<[VmScalar; 3]>;
}

/// The function call context, containing both the user context and the current VM context
/// (which can be used to call into QuakeC functions).
pub struct FnCall<'a, T: ?Sized + 'a = dyn ErasedContext + 'a> {
    pub(crate) context: &'a mut T,
    pub(crate) args: &'a crate::RawArgs,
    pub(crate) strings: &'a StringTable,
    pub(crate) functions: &'a FunctionRegistry,
    pub(crate) reentry: &'a mut dyn Reentry,
}

impl<T: ?Sized> Deref for FnCall<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &*self.context
    }
}

impl<T: ?Sized> DerefMut for FnCall<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut *self.context
    }
}

impl<T: ?Sized> FnCall<'_, T> {
    /// Explicitly get a mutable reference to the user-provided context. This
    /// is also available via the `Deref`/`DerefMut` implementation
    pub fn context_mut(&mut self) -> &mut T {
        self.context
    }

    /// The number of arguments that the builtin was called with (Quake's `pr_argc`). Arguments
    /// past this are `void`.
    pub fn num_args(&self) -> usize {
        self.args.0.len()
    }

    /// Argument `index` read as a vector, if it was passed and its scalars are floats. This is for
    /// untyped arguments (e.g. of variadic builtins like `sprintf`), which are otherwise read as
    /// a single scalar.
    pub fn vector_arg(&self, index: usize) -> Option<glam::Vec3> {
        let [x, y, z] = self.args.0.get(index)?.clone();
        Some(glam::Vec3::new(
            x.try_into().ok()?,
            y.try_into().ok()?,
            z.try_into().ok()?,
        ))
    }

    /// Get an iterator of the arguments to this function. For now, the signature
    /// must be explicitly provided.
    ///
    /// > TODO: The signature should not need to be passed here.
    pub fn arguments(&self, args: &[Type]) -> impl Iterator<Item = anyhow::Result<Value>> {
        // Argument slots always hold a value (`void` if the argument wasn't passed).
        let get = |addr: u16| -> anyhow::Result<VmScalar> {
            Ok(self.args.get(addr.into())?.unwrap_or_default())
        };

        function_args().zip(args).map(move |(i, ty)| match ty {
            Type::Vector => {
                let [x, y, z] = VectorField::FIELDS.map(|field| get(i.addr + field as u16));
                Ok(Value::Vector(glam::Vec3::new(
                    x?.try_into()?,
                    y?.try_into()?,
                    z?.try_into()?,
                )))
            }
            _ => scalar_to_value(get(i.addr)?, self.strings),
        })
    }
}

impl<'a, T: ?Sized> FnCall<'a, T> {
    /// The arguments, typed by the caller, without converting them to [`Value`]s.
    pub fn args(&self) -> BuiltinArgs<'a> {
        BuiltinArgs {
            args: self.args,
            strings: self.strings,
        }
    }

    /// The user-provided context, for as long as this call. The arguments can still be read with
    /// [`BuiltinArgs`] from [`FnCall::args`], taken before this.
    pub fn into_context(self) -> &'a mut T {
        self.context
    }

    /// Splits this into its arguments and the rest of the call, so that arguments borrowed from
    /// the VM (e.g. with [`BuiltinArgs::string_bytes`]) can be held while the context is used.
    pub fn split(self) -> (BuiltinArgs<'a>, Self) {
        (self.args(), self)
    }
}

/// The arguments to a builtin, read as whatever type the builtin expects.
///
/// Arguments past [`BuiltinArgs::len`] weren't passed, and read as zero (or the null string,
/// entity or function).
#[derive(Clone, Copy)]
pub struct BuiltinArgs<'a> {
    args: &'a crate::RawArgs,
    strings: &'a StringTable,
}

impl fmt::Debug for BuiltinArgs<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.args.0.iter()).finish()
    }
}

impl<'a> BuiltinArgs<'a> {
    /// The number of arguments read (the lesser of the number passed and the number in the
    /// builtin's signature).
    pub fn len(&self) -> usize {
        self.args.0.len()
    }

    /// Whether no arguments were read.
    pub fn is_empty(&self) -> bool {
        self.args.0.is_empty()
    }

    fn scalars(&self, index: usize) -> Option<&'a [VmScalar; 3]> {
        self.args.0.get(index)
    }

    fn scalar(&self, index: usize) -> VmScalar {
        self.scalars(index)
            .map(|[x, ..]| x.clone())
            .unwrap_or_default()
    }

    /// Argument `index` as a float.
    pub fn float(&self, index: usize) -> anyhow::Result<f32> {
        match self.scalars(index) {
            Some([VmScalar::Float(f), ..]) => Ok(*f),
            Some([scalar, ..]) => Ok(scalar.clone().try_into()?),
            None => Ok(0.),
        }
    }

    /// Argument `index` as a vector.
    pub fn vector(&self, index: usize) -> anyhow::Result<glam::Vec3> {
        let Some([x, y, z]) = self.scalars(index) else {
            return Ok(glam::Vec3::ZERO);
        };

        let component = |scalar: &VmScalar| -> anyhow::Result<f32> {
            match scalar {
                VmScalar::Float(f) => Ok(*f),
                other => Ok(other.clone().try_into()?),
            }
        };

        Ok(glam::Vec3::new(component(x)?, component(y)?, component(z)?))
    }

    /// Argument `index` as an entity. `None` is the world.
    pub fn entity(&self, index: usize) -> anyhow::Result<EntityRef> {
        match self.scalars(index) {
            Some([VmScalar::Entity(entity), ..]) => Ok(*entity),
            Some([scalar, ..]) => Ok(scalar.clone().try_into()?),
            None => Ok(None),
        }
    }

    /// The bytes of string argument `index`, without allocating, interning or touching reference
    /// counts. The null string is `None`.
    pub fn string_bytes(&self, index: usize) -> anyhow::Result<Option<&'a [u8]>> {
        match self.scalars(index) {
            Some([VmScalar::String(StringRef::Id(id)), ..]) => self.strings.id_bytes(*id),
            Some([VmScalar::String(StringRef::Temp(string)), ..]) => Ok(string.as_bytes()),
            Some([scalar, ..]) => match StringRef::try_from(scalar.clone())? {
                StringRef::Id(id) => self.strings.id_bytes(id),
                StringRef::Temp(_) => unreachable!("only `VmScalar::String` holds a temp string"),
            },
            None => Ok(None),
        }
    }

    /// String argument `index`, as a [`QcString`]. This is a reference count increment for
    /// string literals and strings from the host, but interns suffixes of string literals.
    pub fn string(&self, index: usize) -> anyhow::Result<QcString> {
        match self.scalars(index) {
            Some([VmScalar::String(string), ..]) => self.strings.get(string.clone()),
            Some([scalar, ..]) => self.strings.get(StringRef::try_from(scalar.clone())?),
            None => Ok(QcString::NULL),
        }
    }

    /// Argument `index` as a function.
    pub fn function(&self, index: usize) -> anyhow::Result<crate::Function> {
        let func: crate::progs::VmFunctionRef = self.scalar(index).try_into()?;
        Ok(func.into())
    }

    /// Argument `index` as a field reference.
    pub fn field(&self, index: usize) -> anyhow::Result<crate::FieldRef> {
        let ptr: crate::progs::FieldPtr = self.scalar(index).try_into()?;
        Ok(crate::FieldRef {
            offset: u16::try_from(ptr.0.0)?,
        })
    }

    /// Argument `index` as a [`Value`] of type `ty`. For [`Type::AnyScalar`], the type of the
    /// scalar that was passed decides the type of the value.
    pub fn value(&self, index: usize, ty: Type) -> anyhow::Result<Value> {
        Ok(match ty {
            Type::Void => Value::Void,
            Type::Float => Value::Float(self.float(index)?),
            Type::Vector => Value::Vector(self.vector(index)?),
            Type::Entity => Value::Entity(self.entity(index)?),
            Type::String => Value::String(self.string(index)?),
            Type::Function => Value::Function(self.function(index)?),
            Type::Field => Value::Field(self.field(index)?),
            _ => scalar_to_value(self.scalar(index), self.strings)?,
        })
    }

    /// Argument `index` read as a vector, if it was passed and its scalars are floats. See
    /// [`FnCall::vector_arg`].
    pub fn vector_arg(&self, index: usize) -> Option<glam::Vec3> {
        let [x, y, z] = self.scalars(index)?.clone();
        Some(glam::Vec3::new(
            x.try_into().ok()?,
            y.try_into().ok()?,
            z.try_into().ok()?,
        ))
    }
}

impl<'a> FnCall<'a, dyn ErasedContext + 'a> {
    fn downcast<T>(self) -> Option<FnCall<'a, T>>
    where
        T: Any,
    {
        let FnCall {
            context,
            args,
            strings,
            functions,
            reentry,
        } = self;

        Some(FnCall {
            context: context.dyn_as_any_mut()?.downcast_mut()?,
            args,
            strings,
            functions,
            reentry,
        })
    }
}

impl<'a, T> FnCall<'a, T>
where
    T: ErasedContext,
{
    /// Call a QuakeC function by index or name.
    pub fn call<A, F>(&mut self, function_ref: F, args: A) -> anyhow::Result<ReturnValue<'a>>
    where
        F: Into<FunctionRef>,
        A: QcParams,
    {
        let functions = self.functions;
        let def = functions.get(function_ref)?;
        let function_def = def.as_qc().ok_or_else(|| {
            anyhow::format_err!("Function {:?} is not a QuakeC function", def.name)
        })?;

        let scalars = self.reentry.call_qc(
            self.context,
            &def.name,
            function_def,
            &crate::CallArgs { params: args },
        )?;

        Ok(ReturnValue::new(scalars, self.strings))
    }
}

/// Calls `function` with `call`, letting the context call it itself if it wants to (see
/// [`ErasedContext::dyn_call_builtin`]).
pub(crate) fn call_builtin(
    function: &dyn ErasedFunction,
    call: FnCall<'_>,
) -> anyhow::Result<Value> {
    let args = call.args();
    match call.context.dyn_call_builtin(function, args) {
        Some(result) => result,
        None => function.dyn_call(call),
    }
}

/// Type-erased version of [`Function`], for dynamic dispatch.
pub trait ErasedFunction: QcType + Send + Sync + DynEq {
    /// Dynamic version of [`Function::signature`].
    fn dyn_signature(&self) -> anyhow::Result<ArrayVec<Type, MAX_ARGS>>;

    /// Whether this function uses the host's context ([`FnCall`]'s `Deref`, [`FnCall::context_mut`],
    /// [`FnCall::call`] and so on). Defaults to `true`.
    ///
    /// A function that returns `false` only reads its arguments, so if QuakeC's accesses to the
    /// host are cached (see [`VmOptions::cache_host_access`](crate::VmOptions)), the cache isn't
    /// flushed before calling it. The context it is given is then not the host's own context,
    /// so e.g. downcasting it fails.
    fn dyn_needs_host(&self) -> bool {
        true
    }

    /// Dynamic version of [`Function::call`].
    fn dyn_call<'a, 'b>(&'a self, context: FnCall<'b>) -> anyhow::Result<Value>;
}

impl PartialEq for dyn ErasedFunction {
    fn eq(&self, other: &Self) -> bool {
        self.dyn_eq(other)
    }
}

impl QcType for ErasedEntityHandle {
    fn type_(&self) -> Type {
        Type::Entity
    }

    fn is_null(&self) -> bool {
        false
    }
}

impl<T> ErasedFunction for T
where
    T: Function + PartialEq + Any + Send + Sync,
    T::Context: Sized,
{
    fn dyn_signature(&self) -> anyhow::Result<ArrayVec<Type, MAX_ARGS>> {
        self.signature().map_err(|e| anyhow::format_err!("{e}"))
    }

    fn dyn_call(&self, context: FnCall) -> anyhow::Result<Value> {
        let type_name = std::any::type_name_of_val(&*context.context);
        match context.downcast() {
            Some(context) => Ok(self.call(context).map_err(|e| anyhow::format_err!("{e}"))?),
            None => bail!(
                "Type mismatch for builtin context: expected {}, found {}",
                std::any::type_name::<T::Context>(),
                type_name
            ),
        }
    }
}
