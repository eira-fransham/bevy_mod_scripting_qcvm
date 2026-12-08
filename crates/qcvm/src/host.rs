//! Accesses to globals that the host may provide (see [`QcVm::add_host_globals`]).
//!
//! These are shared between backends, so that every backend marshals host globals in exactly the
//! same way. Each function either handles the access, or says that the access should fall back
//! to the VM's own memory (when the host returns [`AddrError::OutOfRange`]).
//!
//! [`QcVm::add_host_globals`]: crate::QcVm::add_host_globals

use glam::Vec3;

use crate::{
    Type, Value, VectorField,
    progs::{StringTable, VmScalar, VmScalarType},
    scalar_to_value,
    userdata::{AddrError, ErasedContext},
};

/// Reads the scalar global at `index`, which must be a host address.
///
/// Returns `None` if the host doesn't provide it, in which case it should be read from memory.
pub(crate) fn get_scalar(
    context: &dyn ErasedContext,
    index: usize,
) -> anyhow::Result<Option<VmScalar>> {
    match context.dyn_global(index.try_into()?, Type::AnyScalar) {
        Ok(val) => Ok(Some(val.try_scalar(VectorField::XOrScalar)?)),
        Err(AddrError::Other { error }) => Err(error),
        Err(AddrError::OutOfRange) => Ok(None),
    }
}

/// Reads the vector global at `index`, which must be a host address, as a whole.
///
/// Returns `None` if the host doesn't provide a vector there, in which case each component should
/// be read separately.
pub(crate) fn get_vec3(context: &dyn ErasedContext, index: usize) -> anyhow::Result<Option<Vec3>> {
    match context.dyn_global(index.try_into()?, Type::Vector) {
        Ok(val) => Ok(Some(val.try_into()?)),
        Err(AddrError::Other { error }) => Err(error),
        Err(AddrError::OutOfRange) => Ok(None),
    }
}

/// Stores `value` in the scalar global at `index`, which must be a host address.
///
/// Returns `Some` with the value to store in memory if the host doesn't provide the global. This
/// may differ from `value`, as an untyped word takes the type of the host's global.
pub(crate) fn set_scalar(
    context: &mut dyn ErasedContext,
    strings: &StringTable,
    index: usize,
    mut value: VmScalar,
) -> anyhow::Result<Option<VmScalar>> {
    // An untyped word stored into a host global takes the type of that global.
    if let VmScalar::Bits(bits) = value
        && let Some(ty) = context.dyn_global_type(index.try_into()?)
    {
        let scalar_ty = match ty {
            Type::Float | Type::Vector => Some(VmScalarType::Float),
            Type::String => Some(VmScalarType::String),
            Type::Entity => Some(VmScalarType::Entity),
            Type::Function => Some(VmScalarType::Function),
            Type::Field => Some(VmScalarType::FieldRef),
            Type::AnyScalar | Type::Void => None,
        };
        if let Some(scalar_ty) = scalar_ty {
            value = VmScalar::bits_as(scalar_ty, bits)?;
        }
    }

    // Pointers only exist inside the VM, so they can't be host globals.
    if !matches!(value, VmScalar::Global(_) | VmScalar::EntityField(..)) {
        let host_value = scalar_to_value(value.clone(), strings)?;
        match context.dyn_set_global(index.try_into()?, host_value) {
            Ok(()) => return Ok(None),
            Err(AddrError::Other { error }) => return Err(error),
            Err(AddrError::OutOfRange) => {}
        }
    }

    Ok(Some(value))
}

/// Stores `value` in the vector global at `index`, which must be a host address, as a whole.
///
/// Returns `false` if the host doesn't provide a vector there, in which case each component should
/// be stored separately.
pub(crate) fn set_vec3(
    context: &mut dyn ErasedContext,
    index: usize,
    value: Vec3,
) -> anyhow::Result<bool> {
    match context.dyn_set_global(index.try_into()?, Value::Vector(value)) {
        Ok(()) => Ok(true),
        Err(AddrError::Other { error }) => Err(error),
        Err(AddrError::OutOfRange) => Ok(false),
    }
}
