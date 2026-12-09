//! Builtins written as typed Rust functions.

use std::{borrow::Cow, fmt, sync::Arc};

use bevy_ecs::{entity::Entity, world::World};
use bevy_log::warn;
use bevy_math::Vec3;
use qcvm::{
    MAX_ARGS, Type, Value,
    arrayvec::ArrayVec,
    userdata::{BuiltinArgs, ErasedFunction, FnCall, QcType},
};

use crate::{
    ArgContext, FromQcArg, FromQcReturn, HostCtx, IntoQcArgs, IntoQcValue, QcFunction, QcStorage,
    QcVmInstance, context::SkipBuiltin,
};

/// What a builtin that takes `&mut QcCall` as its first argument can use: the world, the VM that
/// is running and the arguments it was called with.
pub struct QcCall<'a> {
    host: HostCtx<'a>,
    args: BuiltinArgs<'a>,
}

impl<'a> QcCall<'a> {
    /// The host's context.
    pub fn host(&self) -> &HostCtx<'a> {
        &self.host
    }

    /// The host's context, mutably.
    pub fn host_mut(&mut self) -> &mut HostCtx<'a> {
        &mut self.host
    }

    /// The world.
    pub fn world(&self) -> &World {
        self.host.world()
    }

    /// The world, mutably. This can be used to call into QuakeC again (see
    /// [`QcVmExt`](crate::QcVmExt)), though [`QcCall::call`] is simpler.
    pub fn world_mut(&mut self) -> &mut World {
        self.host.world_mut()
    }

    /// The worldspawn of the VM that is running.
    pub fn worldspawn(&self) -> Entity {
        self.host.worldspawn()
    }

    /// The VM that is running.
    pub fn instance(&self) -> QcVmInstance {
        self.host.instance()
    }

    /// The storage of the VM that is running.
    pub fn storage(&self) -> &'a Arc<dyn QcStorage> {
        self.host.storage()
    }

    /// The storage of the VM that is running, as a `T`.
    pub fn storage_as<T: QcStorage>(&self) -> anyhow::Result<&'a T> {
        self.host.storage().downcast_ref().ok_or_else(|| {
            anyhow::format_err!(
                "The storage of this VM isn't a {}",
                std::any::type_name::<T>()
            )
        })
    }

    /// The number of arguments that the builtin was called with (Quake's `pr_argc`), up to the
    /// number that its signature takes.
    pub fn argc(&self) -> usize {
        self.args.len()
    }

    /// The raw arguments, which can be read as any type.
    pub fn args(&self) -> BuiltinArgs<'a> {
        self.args
    }

    /// Argument `index` read as a vector, if it was passed and its scalars are floats.
    pub fn vector_arg(&self, index: usize) -> Option<Vec3> {
        self.args.vector_arg(index)
    }

    /// The entity that a QuakeC entity reference refers to (worldspawn for `world`).
    pub fn entity(&self, entity: qcvm::EntityRef) -> Entity {
        self.host.entity(entity)
    }

    /// Calls the QuakeC (or host) function `function` with `args`, returning its result as `R`.
    pub fn call<R: FromQcReturn>(
        &mut self,
        function: impl Into<QcFunction>,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<R> {
        self.host.call(function, args)
    }
}

impl fmt::Debug for QcCall<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QcCall")
            .field("worldspawn", &self.host.worldspawn())
            .field("args", &self.args)
            .finish_non_exhaustive()
    }
}

/// Marks builtins that don't take a [`QcCall`].
pub struct Pure;

/// Marks builtins that take a [`QcCall`] as their first argument.
pub struct WithCall;

/// Rust functions that can be registered as builtins: closures and functions taking up to
/// [`MAX_ARGS`] [`FromQcArg`]s (optionally after a leading `&mut QcCall`) and returning an
/// [`IntoQcValue`]. `M` only distinguishes the implementations.
pub trait QcBuiltinFn<M>: Send + Sync + 'static {
    /// Whether the builtin uses the host (see [`ErasedFunction::dyn_needs_host`]).
    const NEEDS_HOST: bool;

    /// The types of the builtin's arguments.
    fn signature() -> ArrayVec<Type, MAX_ARGS>;

    /// Calls the builtin with `args`. `host` is only `None` if the builtin doesn't need it (see
    /// [`QcBuiltinFn::NEEDS_HOST`]).
    fn call(&self, host: Option<&mut HostCtx<'_>>, args: BuiltinArgs<'_>) -> anyhow::Result<Value>;
}

/// Adds the type of argument `A` to `signature`.
fn push_arg<A: FromQcArg>(signature: &mut ArrayVec<Type, MAX_ARGS>) {
    if A::REST {
        while signature.try_push(Type::AnyScalar).is_ok() {}
    } else {
        // Arguments past `MAX_ARGS` can't be passed, so they always read as zero.
        let _ = signature.try_push(A::TYPE);
    }
}

/// The error for a builtin that needs the host but was called without it.
fn no_host() -> anyhow::Error {
    anyhow::format_err!(
        "This builtin needs the host, but was called without it (only VMs loaded by \
         `bevy_qcvm_scripting` can call it)"
    )
}

/// A failure to read an argument: either an error, or a removed entity (see [`SkipBuiltin`]),
/// which makes the builtin return zero without running.
fn arg_error(error: anyhow::Error) -> anyhow::Result<Value> {
    match error.downcast_ref::<SkipBuiltin>() {
        Some(skip) => {
            warn!("Builtin passed a removed entity ({}), returning zero", skip.0);
            Ok(Value::Void)
        }
        None => Err(error),
    }
}

/// Defines functions that call `f` with `args`, so that only the first of the two `Fn` bounds of
/// a builtin is used to call it.
macro_rules! call_with {
    ($pure:ident, $with_call:ident; $($arg:ident),*) => {
        #[allow(non_snake_case, clippy::too_many_arguments)]
        fn $pure<Ret, $($arg),*>(f: &impl Fn($($arg),*) -> Ret, $($arg: $arg),*) -> Ret {
            f($($arg),*)
        }

        #[allow(non_snake_case, clippy::too_many_arguments)]
        fn $with_call<'a, Ret, $($arg),*>(
            f: &impl Fn(&mut QcCall<'a>, $($arg),*) -> Ret,
            call: &mut QcCall<'a>,
            $($arg: $arg),*
        ) -> Ret {
            f(call, $($arg),*)
        }
    };
}

macro_rules! builtin_fn {
    ($pure:ident, $with_call:ident; $($arg:ident),*) => {
        call_with!($pure, $with_call; $($arg),*);

        impl<Func, Ret, $($arg),*> QcBuiltinFn<(Pure, fn($($arg,)*) -> Ret)> for Func
        where
            Func: Send + Sync + 'static,
            Func: Fn($($arg),*) -> Ret,
            Func: for<'a> Fn($(<$arg as FromQcArg>::Item<'a>),*) -> Ret,
            Ret: IntoQcValue,
            $($arg: FromQcArg + 'static,)*
        {
            const NEEDS_HOST: bool = false $(|| $arg::NEEDS_HOST)* || Ret::NEEDS_HOST;

            fn signature() -> ArrayVec<Type, MAX_ARGS> {
                #[allow(unused_mut)]
                let mut signature = ArrayVec::new();
                $(push_arg::<$arg>(&mut signature);)*
                signature
            }

            #[allow(non_snake_case, unused_mut, unused_variables, unused_assignments)]
            fn call(
                &self,
                host: Option<&mut HostCtx<'_>>,
                args: BuiltinArgs<'_>,
            ) -> anyhow::Result<Value> {
                let host = match host {
                    Some(host) => Some(host.reborrow()),
                    None if <Self as QcBuiltinFn<_>>::NEEDS_HOST => return Err(no_host()),
                    None => None,
                };
                let cx = ArgContext::new(host.as_ref());

                let mut index = 0;
                $(
                    let $arg = match <$arg as FromQcArg>::from_arg(&args, index, &cx) {
                        Ok(arg) => arg,
                        Err(error) => return arg_error(error),
                    };
                    index += 1;
                )*

                $pure::<Ret, $(<$arg as FromQcArg>::Item<'_>),*>(self, $($arg),*)
                    .into_qc_value(&cx)
            }
        }

        impl<Func, Ret, $($arg),*> QcBuiltinFn<(WithCall, fn($($arg,)*) -> Ret)> for Func
        where
            Func: Send + Sync + 'static,
            Func: Fn(&mut QcCall<'_>, $($arg),*) -> Ret,
            Func: for<'a, 'c> Fn(&'c mut QcCall<'a>, $(<$arg as FromQcArg>::Item<'a>),*) -> Ret,
            Ret: IntoQcValue,
            $($arg: FromQcArg + 'static,)*
        {
            const NEEDS_HOST: bool = true;

            fn signature() -> ArrayVec<Type, MAX_ARGS> {
                #[allow(unused_mut)]
                let mut signature = ArrayVec::new();
                $(push_arg::<$arg>(&mut signature);)*
                signature
            }

            #[allow(non_snake_case, unused_mut, unused_variables, unused_assignments)]
            fn call(
                &self,
                host: Option<&mut HostCtx<'_>>,
                args: BuiltinArgs<'_>,
            ) -> anyhow::Result<Value> {
                let host = host.ok_or_else(no_host)?;
                let mut qc_call = QcCall { host: host.reborrow(), args };

                let mut index = 0;
                $(
                    let $arg = match <$arg as FromQcArg>::from_arg(
                        &qc_call.args,
                        index,
                        &ArgContext::new(Some(&qc_call.host.reborrow())),
                    ) {
                        Ok(arg) => arg,
                        Err(error) => return arg_error(error),
                    };
                    index += 1;
                )*

                let ret = $with_call::<Ret, $(<$arg as FromQcArg>::Item<'_>),*>(
                    self,
                    &mut qc_call,
                    $($arg),*
                );
                ret.into_qc_value(&ArgContext::new(Some(&qc_call.host.reborrow())))
            }
        }
    };
}

builtin_fn!(call0, call0_with;);
builtin_fn!(call1, call1_with; A0);
builtin_fn!(call2, call2_with; A0, A1);
builtin_fn!(call3, call3_with; A0, A1, A2);
builtin_fn!(call4, call4_with; A0, A1, A2, A3);
builtin_fn!(call5, call5_with; A0, A1, A2, A3, A4);
builtin_fn!(call6, call6_with; A0, A1, A2, A3, A4, A5);
builtin_fn!(call7, call7_with; A0, A1, A2, A3, A4, A5, A6);
builtin_fn!(call8, call8_with; A0, A1, A2, A3, A4, A5, A6, A7);

/// A builtin that is called by [`HostCtx`] (see
/// [`ErasedContext::dyn_call_builtin`](qcvm::userdata::ErasedContext::dyn_call_builtin)), which is
/// what [`QcBuiltinFn`]s are registered as. It is one concrete type so that the context can find
/// it by downcasting.
pub(crate) struct HostBuiltin {
    name: Cow<'static, str>,
    signature: ArrayVec<Type, MAX_ARGS>,
    needs_host: bool,
    #[expect(clippy::type_complexity, reason = "only used here")]
    function: Box<
        dyn Fn(Option<&mut HostCtx<'_>>, BuiltinArgs<'_>) -> anyhow::Result<Value> + Send + Sync,
    >,
}

impl HostBuiltin {
    pub(crate) fn new<F, M>(name: Cow<'static, str>, function: F) -> Self
    where
        F: QcBuiltinFn<M>,
    {
        Self {
            name,
            signature: F::signature(),
            needs_host: F::NEEDS_HOST,
            function: Box::new(move |host, args| function.call(host, args)),
        }
    }

    /// Calls the builtin. `host` may only be `None` if it doesn't need the host.
    pub(crate) fn call(
        &self,
        host: Option<&mut HostCtx<'_>>,
        args: BuiltinArgs<'_>,
    ) -> anyhow::Result<Value> {
        (self.function)(host, args)
    }
}

impl fmt::Debug for HostBuiltin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "builtin {}", self.name)
    }
}

impl PartialEq for HostBuiltin {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl QcType for HostBuiltin {
    fn type_(&self) -> Type {
        Type::Function
    }

    fn is_null(&self) -> bool {
        false
    }
}

impl ErasedFunction for HostBuiltin {
    fn dyn_signature(&self) -> anyhow::Result<ArrayVec<Type, MAX_ARGS>> {
        Ok(self.signature.clone())
    }

    fn dyn_needs_host(&self) -> bool {
        self.needs_host
    }

    /// Only called without the host: [`HostCtx`] calls builtins itself.
    fn dyn_call(&self, call: FnCall<'_>) -> anyhow::Result<Value> {
        if self.needs_host {
            return Err(no_host());
        }
        self.call(None, call.args())
    }
}
