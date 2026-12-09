//! Function values.

use std::{
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

use bevy_reflect::{Reflect, std_traits::ReflectDefault};
use qcvm::{Function, FunctionIndex, FunctionRef, QcString, Value, userdata::ErasedFunction};

/// A QuakeC function value: a function defined by the `progs.dat` (QuakeC or a builtin), by its
/// index in its function table, or a host function.
///
/// Indices are only meaningful for the VM the value came from, and refer to whatever function has
/// that index after the VM is reloaded. Cloning is cheap.
#[derive(Clone, Reflect)]
#[reflect(opaque, Clone, Debug, PartialEq, Hash, Default)]
pub struct QcFunction(Function);

impl QcFunction {
    /// The null function.
    pub const NULL: Self = Self(Function::NULL);

    /// The function with index `index` in the function table.
    pub const fn from_index(index: i32) -> Self {
        Self(Function::Index(FunctionIndex(index)))
    }

    /// A function provided by the host.
    pub fn host(function: Arc<dyn ErasedFunction>) -> Self {
        Self(Function::Host(function))
    }

    /// Whether this is the null function.
    pub fn is_null(&self) -> bool {
        matches!(self.0, Function::Index(FunctionIndex(0)))
    }

    /// Its index in the function table, if it is defined by the `progs.dat`.
    pub fn index(&self) -> Option<FunctionIndex> {
        match &self.0 {
            Function::Index(index) => Some(*index),
            Function::Host(_) => None,
        }
    }

    /// The function that the `progs.dat` defines with this index, if there is one.
    pub fn def<'vm>(&self, vm: &'vm qcvm::QcVm) -> Option<&'vm qcvm::FunctionDef> {
        vm.functions().get_by_index(self.index()?.0).ok()
    }

    /// The name of the function in `vm`, if it is defined by the `progs.dat`.
    pub fn name(&self, vm: &qcvm::QcVm) -> Option<QcString> {
        self.def(vm).map(|def| def.name.clone())
    }

    /// The `qcvm` function value.
    pub fn as_function(&self) -> &Function {
        &self.0
    }

    /// Converts this to a `qcvm` value.
    pub fn to_value(&self) -> Value {
        Value::Function(self.0.clone())
    }

    /// The function of a `qcvm` value: functions, and the null function for `void`.
    pub fn from_value(value: Value) -> anyhow::Result<Self> {
        match value {
            Value::Function(function) => Ok(Self(function)),
            Value::Void => Ok(Self::NULL),
            other => anyhow::bail!("Expected a function, found {}", other.type_()),
        }
    }
}

impl Default for QcFunction {
    fn default() -> Self {
        Self::NULL
    }
}

impl From<Function> for QcFunction {
    fn from(value: Function) -> Self {
        Self(value)
    }
}

impl From<FunctionIndex> for QcFunction {
    fn from(value: FunctionIndex) -> Self {
        Self(Function::Index(value))
    }
}

impl From<QcFunction> for Function {
    fn from(value: QcFunction) -> Self {
        value.0
    }
}

impl From<QcFunction> for Value {
    fn from(value: QcFunction) -> Self {
        Value::Function(value.0)
    }
}

impl TryFrom<QcFunction> for FunctionRef {
    type Error = anyhow::Error;

    fn try_from(value: QcFunction) -> anyhow::Result<Self> {
        match value.0 {
            Function::Index(index) => Ok(index.into()),
            Function::Host(_) => anyhow::bail!("Host functions can't be called by reference"),
        }
    }
}

impl fmt::Debug for QcFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Function::Index(index) => f.debug_tuple("QcFunction").field(&index.0).finish(),
            Function::Host(function) => f.debug_tuple("QcFunction").field(function).finish(),
        }
    }
}

/// The identity of a host function, for comparisons.
fn host_ptr(function: &Arc<dyn ErasedFunction>) -> *const () {
    Arc::as_ptr(function).cast()
}

impl PartialEq for QcFunction {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Function::Index(a), Function::Index(b)) => a == b,
            (Function::Host(a), Function::Host(b)) => host_ptr(a) == host_ptr(b),
            _ => false,
        }
    }
}

impl Eq for QcFunction {}

impl Hash for QcFunction {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.0 {
            Function::Index(index) => (0u8, index.0).hash(state),
            Function::Host(function) => (1u8, host_ptr(function)).hash(state),
        }
    }
}
