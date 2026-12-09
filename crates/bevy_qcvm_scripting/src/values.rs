//! Conversions between Rust values and QuakeC values, for builtins and calls into QuakeC.

use std::borrow::Cow;

use bevy_ecs::entity::Entity;
use bevy_math::Vec3;
use qcvm::{
    EntityRef, MAX_ARGS, QcString, ReturnValue, Type, Value, arrayvec::ArrayVec,
    userdata::BuiltinArgs,
};

use crate::{HostCtx, QcField, QcFunction, context::SkipBuiltin};

/// What conversions have access to: the host's context, if the conversion needs it (see
/// [`FromQcArg::NEEDS_HOST`] and [`IntoQcValue::NEEDS_HOST`]).
#[derive(Clone, Copy)]
pub struct ArgContext<'a> {
    host: Option<&'a HostCtx<'a>>,
}

impl<'a> ArgContext<'a> {
    pub(crate) fn new(host: Option<&'a HostCtx<'a>>) -> Self {
        Self { host }
    }

    /// The host's context, which is only available to conversions that need it.
    pub fn host(&self) -> anyhow::Result<&'a HostCtx<'a>> {
        self.host.ok_or_else(|| {
            anyhow::format_err!("This conversion needs the host, but its `NEEDS_HOST` is false")
        })
    }
}

/// Types that builtins can take as arguments.
///
/// [`FromQcArg::Item`] is the type that is passed, which can borrow from the VM (e.g.
/// [`QcStr`]). For types that don't borrow, it's the type itself.
pub trait FromQcArg {
    /// The argument, borrowing from the VM for `'a`.
    type Item<'a>;
    /// The type that QuakeC passes the argument as.
    const TYPE: Type;
    /// Whether this takes every remaining argument (see [`QcRest`]). It must be the last.
    const REST: bool = false;
    /// Whether reading this needs the host's context (e.g. to find out whether an entity was
    /// removed). Builtins that don't need the host are cheaper to call.
    const NEEDS_HOST: bool = false;

    /// Reads argument `index`.
    fn from_arg<'a>(
        args: &BuiltinArgs<'a>,
        index: usize,
        cx: &ArgContext<'_>,
    ) -> anyhow::Result<Self::Item<'a>>;
}

/// Types that can be passed to QuakeC: returned by builtins, or passed as arguments to QuakeC
/// functions.
pub trait IntoQcValue {
    /// Whether converting this needs the host's context (e.g. to check that an entity belongs to
    /// the VM).
    const NEEDS_HOST: bool = false;

    /// Converts this to a QuakeC value.
    fn into_qc_value(self, cx: &ArgContext<'_>) -> anyhow::Result<Value>;
}

/// Types that the return value of a QuakeC function can be read as.
pub trait FromQcReturn: Sized {
    /// Reads `value`, returned by QuakeC running with `host`.
    fn from_return(value: &ReturnValue<'_>, host: &HostCtx<'_>) -> anyhow::Result<Self>;
}

/// The arguments of a call into QuakeC: tuples of up to [`MAX_ARGS`] [`IntoQcValue`]s, or
/// [`Value`]s.
pub trait IntoQcArgs {
    /// Converts the arguments.
    fn into_qc_args(self, cx: &ArgContext<'_>) -> anyhow::Result<ArrayVec<Value, MAX_ARGS>>;
}

// Strings =========================================================================================

/// A string argument, borrowed from the VM (from the `progs.dat`'s strings or from the string
/// that was passed) without copying or interning it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct QcStr<'a>(Option<&'a [u8]>);

impl<'a> QcStr<'a> {
    /// The null string.
    pub const NULL: Self = Self(None);

    /// The bytes of the string. The null string is empty.
    pub fn as_bytes(&self) -> &'a [u8] {
        self.0.unwrap_or_default()
    }

    /// The bytes of the string, or `None` for the null string.
    pub fn bytes(&self) -> Option<&'a [u8]> {
        self.0
    }

    /// Whether this is the null string.
    pub fn is_null(&self) -> bool {
        self.0.is_none()
    }

    /// Whether this is the null string or empty.
    pub fn is_null_or_empty(&self) -> bool {
        self.as_bytes().is_empty()
    }

    /// The string as UTF-8, replacing invalid sequences.
    pub fn to_str_lossy(&self) -> Cow<'a, str> {
        String::from_utf8_lossy(self.as_bytes())
    }

    /// The string as a [`QcString`], which interns it.
    pub fn to_qc_string(&self) -> QcString {
        match self.0 {
            Some(bytes) => QcString::from_bytes_without_nul(bytes),
            None => QcString::NULL,
        }
    }
}

impl std::fmt::Debug for QcStr<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(bytes) => std::fmt::Debug::fmt(&String::from_utf8_lossy(bytes), f),
            None => f.write_str("NULL"),
        }
    }
}

impl std::fmt::Display for QcStr<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.to_str_lossy(), f)
    }
}

impl FromQcArg for QcStr<'static> {
    type Item<'a> = QcStr<'a>;
    const TYPE: Type = Type::String;

    fn from_arg<'a>(
        args: &BuiltinArgs<'a>,
        index: usize,
        _: &ArgContext<'_>,
    ) -> anyhow::Result<QcStr<'a>> {
        Ok(QcStr(args.string_bytes(index)?))
    }
}

impl IntoQcValue for QcStr<'_> {
    fn into_qc_value(self, _: &ArgContext<'_>) -> anyhow::Result<Value> {
        Ok(Value::String(self.to_qc_string()))
    }
}

// Entities ========================================================================================

/// An entity argument that may have been removed.
///
/// Under [`RemovedEntities::Zero`](crate::RemovedEntities::Zero), builtins that are passed a
/// removed entity aren't run and return zero, as there is usually nothing useful they can do with
/// it. A builtin that takes this instead of [`Entity`] opts out of that for this argument, and is
/// passed the removed entity as-is. This is for e.g. Quake's `find` and `nextent`, which are
/// passed an entity only as the edict to continue searching from, which QuakeC has often just
/// removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MaybeRemoved(pub Entity);

fn entity_arg(args: &BuiltinArgs<'_>, index: usize, cx: &ArgContext<'_>) -> anyhow::Result<Entity> {
    let host = cx.host()?;
    let entity = host.entity(args.entity(index)?);
    if host.is_removed(entity) {
        return Err(SkipBuiltin(entity).into());
    }
    Ok(entity)
}

impl FromQcArg for Entity {
    type Item<'a> = Entity;
    const TYPE: Type = Type::Entity;
    const NEEDS_HOST: bool = true;

    fn from_arg(args: &BuiltinArgs<'_>, index: usize, cx: &ArgContext<'_>) -> anyhow::Result<Self> {
        entity_arg(args, index, cx)
    }
}

/// `world` is `None`.
impl FromQcArg for Option<Entity> {
    type Item<'a> = Option<Entity>;
    const TYPE: Type = Type::Entity;
    const NEEDS_HOST: bool = true;

    fn from_arg(args: &BuiltinArgs<'_>, index: usize, cx: &ArgContext<'_>) -> anyhow::Result<Self> {
        if args.entity(index)?.is_none() {
            return Ok(None);
        }
        entity_arg(args, index, cx).map(Some)
    }
}

impl FromQcArg for MaybeRemoved {
    type Item<'a> = MaybeRemoved;
    const TYPE: Type = Type::Entity;
    const NEEDS_HOST: bool = true;

    fn from_arg(args: &BuiltinArgs<'_>, index: usize, cx: &ArgContext<'_>) -> anyhow::Result<Self> {
        Ok(MaybeRemoved(cx.host()?.entity(args.entity(index)?)))
    }
}

impl IntoQcValue for Entity {
    const NEEDS_HOST: bool = true;

    fn into_qc_value(self, cx: &ArgContext<'_>) -> anyhow::Result<Value> {
        let host = cx.host()?;
        host.check_owner(self)?;
        Ok(Value::Entity(host.entity_ref(self)))
    }
}

impl IntoQcValue for MaybeRemoved {
    const NEEDS_HOST: bool = true;

    fn into_qc_value(self, cx: &ArgContext<'_>) -> anyhow::Result<Value> {
        self.0.into_qc_value(cx)
    }
}

impl FromQcReturn for Entity {
    fn from_return(value: &ReturnValue<'_>, host: &HostCtx<'_>) -> anyhow::Result<Self> {
        Ok(host.entity(value.entity()?))
    }
}

/// `world` is `None`.
impl FromQcReturn for Option<Entity> {
    fn from_return(value: &ReturnValue<'_>, host: &HostCtx<'_>) -> anyhow::Result<Self> {
        Ok(value.entity()?.map(|bits| host.entity(Some(bits))))
    }
}

// Rest arguments ==================================================================================

/// Every argument from this one on, for variadic builtins like `dprint` and `sprintf`. It must
/// be the last argument.
///
/// Only the arguments that QuakeC passed are included (Quake's `pr_argc`). Their types aren't
/// known, so each [`QcArg`] is read as whatever the builtin expects.
#[derive(Clone, Copy, Debug)]
pub struct QcRest<'a> {
    args: BuiltinArgs<'a>,
    start: usize,
}

impl<'a> QcRest<'a> {
    /// The number of arguments.
    pub fn len(&self) -> usize {
        self.args.len().saturating_sub(self.start)
    }

    /// Whether there are no arguments.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Argument `index` (counting from the first argument of the rest).
    pub fn get(&self, index: usize) -> Option<QcArg<'a>> {
        (index < self.len()).then_some(QcArg {
            args: self.args,
            index: self.start + index,
        })
    }

    /// The arguments.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = QcArg<'a>> + 'a {
        let args = self.args;
        (self.start..self.args.len().max(self.start)).map(move |index| QcArg { args, index })
    }

    /// The arguments read as strings and concatenated, as Quake's `dprint` etc. do.
    pub fn concat_lossy(&self) -> String {
        let mut out = String::new();
        for arg in self.iter() {
            out.push_str(&arg.string_lossy());
        }
        out
    }

    /// The arguments read as strings and concatenated, keeping QuakeC's (not necessarily UTF-8)
    /// bytes.
    pub fn concat_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for arg in self.iter() {
            out.extend_from_slice(arg.str().as_bytes());
        }
        out
    }
}

impl FromQcArg for QcRest<'static> {
    type Item<'a> = QcRest<'a>;
    const TYPE: Type = Type::AnyScalar;
    const REST: bool = true;

    fn from_arg<'a>(
        args: &BuiltinArgs<'a>,
        index: usize,
        _: &ArgContext<'_>,
    ) -> anyhow::Result<QcRest<'a>> {
        Ok(QcRest {
            args: *args,
            start: index,
        })
    }
}

/// An argument of unknown type, from [`QcRest`].
#[derive(Clone, Copy, Debug)]
pub struct QcArg<'a> {
    args: BuiltinArgs<'a>,
    index: usize,
}

impl<'a> QcArg<'a> {
    /// The argument as a float. Strings and other scalars read as their bits.
    pub fn float(&self) -> anyhow::Result<f32> {
        self.args.float(self.index)
    }

    /// The argument as a vector, if its scalars are floats.
    pub fn vector(&self) -> Option<Vec3> {
        self.args.vector_arg(self.index)
    }

    /// The argument as a string, borrowed. Arguments that aren't strings are the null string.
    pub fn str(&self) -> QcStr<'a> {
        QcStr(self.args.string_bytes(self.index).ok().flatten())
    }

    /// The argument as a string, as UTF-8.
    pub fn string_lossy(&self) -> Cow<'a, str> {
        self.str().to_str_lossy()
    }

    /// The argument as an entity reference (`None` is `world`). See [`HostCtx::entity`].
    pub fn entity_ref(&self) -> anyhow::Result<EntityRef> {
        self.args.entity(self.index)
    }

    /// The argument as a value of type `ty`, or of the type of its scalar for
    /// [`Type::AnyScalar`].
    pub fn value(&self, ty: Type) -> anyhow::Result<Value> {
        self.args.value(self.index, ty)
    }
}

// Other values ====================================================================================

macro_rules! simple_arg {
    ($($ty:ty => $type_:ident, |$args:ident, $index:ident| $read:expr;)*) => {
        $(
            impl FromQcArg for $ty {
                type Item<'a> = $ty;
                const TYPE: Type = Type::$type_;

                fn from_arg(
                    $args: &BuiltinArgs<'_>,
                    $index: usize,
                    _: &ArgContext<'_>,
                ) -> anyhow::Result<Self> {
                    $read
                }
            }
        )*
    };
}

simple_arg! {
    f32 => Float, |args, index| args.float(index);
    f64 => Float, |args, index| args.float(index).map(f64::from);
    bool => Float, |args, index| args.float(index).map(|f| f != 0.);
    Vec3 => Vector, |args, index| args.vector(index);
    [f32; 3] => Vector, |args, index| args.vector(index).map(|v| v.to_array());
    QcString => String, |args, index| args.string(index);
    QcFunction => Function, |args, index| args.function(index).map(QcFunction::from);
    QcField => Field, |args, index| args.field(index).map(QcField::from);
    Value => AnyScalar, |args, index| args.value(index, Type::AnyScalar);
}

/// The null function is `None`.
impl FromQcArg for Option<QcFunction> {
    type Item<'a> = Option<QcFunction>;
    const TYPE: Type = Type::Function;

    fn from_arg(args: &BuiltinArgs<'_>, index: usize, _: &ArgContext<'_>) -> anyhow::Result<Self> {
        let function = QcFunction::from(args.function(index)?);
        Ok((!function.is_null()).then_some(function))
    }
}

macro_rules! simple_value {
    ($($ty:ty => |$this:ident| $value:expr;)*) => {
        $(
            impl IntoQcValue for $ty {
                fn into_qc_value(self, _: &ArgContext<'_>) -> anyhow::Result<Value> {
                    let $this = self;
                    Ok($value)
                }
            }
        )*
    };
}

simple_value! {
    () => |_this| Value::Void;
    f32 => |this| Value::Float(this);
    f64 => |this| Value::Float(this as f32);
    bool => |this| Value::Float(if this { 1. } else { 0. });
    Vec3 => |this| Value::Vector(this);
    [f32; 3] => |this| Value::Vector(this.into());
    QcString => |this| Value::String(this);
    &str => |this| Value::String(QcString::from_str(this));
    String => |this| Value::String(QcString::from_str(&this));
    QcFunction => |this| this.to_value();
    QcField => |this| Value::Field(this.into());
    Value => |this| this;
}

/// `None` is zero (e.g. `world`, the null string or the null function).
impl<T: IntoQcValue> IntoQcValue for Option<T> {
    const NEEDS_HOST: bool = T::NEEDS_HOST;

    fn into_qc_value(self, cx: &ArgContext<'_>) -> anyhow::Result<Value> {
        match self {
            Some(value) => value.into_qc_value(cx),
            None => Ok(Value::Void),
        }
    }
}

impl<T: IntoQcValue, E: Into<anyhow::Error>> IntoQcValue for Result<T, E> {
    const NEEDS_HOST: bool = T::NEEDS_HOST;

    fn into_qc_value(self, cx: &ArgContext<'_>) -> anyhow::Result<Value> {
        self.map_err(Into::into)?.into_qc_value(cx)
    }
}

macro_rules! simple_return {
    ($($ty:ty => |$value:ident| $read:expr;)*) => {
        $(
            impl FromQcReturn for $ty {
                fn from_return($value: &ReturnValue<'_>, _: &HostCtx<'_>) -> anyhow::Result<Self> {
                    $read
                }
            }
        )*
    };
}

simple_return! {
    () => |_value| Ok(());
    f32 => |value| value.float();
    bool => |value| value.float().map(|f| f != 0.);
    Vec3 => |value| value.vector();
    QcString => |value| value.string();
    QcFunction => |value| value.function().map(QcFunction::from);
    QcField => |value| value.field().map(QcField::from);
    Value => |value| value.scalar();
}

// Argument lists ==================================================================================

impl IntoQcArgs for ArrayVec<Value, MAX_ARGS> {
    fn into_qc_args(self, _: &ArgContext<'_>) -> anyhow::Result<ArrayVec<Value, MAX_ARGS>> {
        Ok(self)
    }
}

impl IntoQcArgs for Vec<Value> {
    fn into_qc_args(self, _: &ArgContext<'_>) -> anyhow::Result<ArrayVec<Value, MAX_ARGS>> {
        if self.len() > MAX_ARGS {
            anyhow::bail!("{} arguments is more than {MAX_ARGS}", self.len());
        }
        Ok(self.into_iter().collect())
    }
}

macro_rules! args_tuple {
    ($($arg:ident),*) => {
        impl<$($arg: IntoQcValue),*> IntoQcArgs for ($($arg,)*) {
            #[allow(non_snake_case, unused_mut, unused_variables)]
            fn into_qc_args(self, cx: &ArgContext<'_>) -> anyhow::Result<ArrayVec<Value, MAX_ARGS>> {
                let ($($arg,)*) = self;
                let mut out = ArrayVec::new();
                $(out.push($arg.into_qc_value(cx)?);)*
                Ok(out)
            }
        }
    };
}

args_tuple!();
args_tuple!(A);
args_tuple!(A, B);
args_tuple!(A, B, C);
args_tuple!(A, B, C, D);
args_tuple!(A, B, C, D, E);
args_tuple!(A, B, C, D, E, F);
args_tuple!(A, B, C, D, E, F, G);
args_tuple!(A, B, C, D, E, F, G, H);
