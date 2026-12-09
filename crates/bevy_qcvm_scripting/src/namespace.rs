//! Registering builtins.

use std::{any::TypeId, borrow::Cow, fmt, marker::PhantomData, sync::Arc};

use bevy_ecs::{resource::Resource, world::World};
use parking_lot::RwLock;
use qcvm::userdata::ErasedFunction;

use crate::builtin::{QcBuiltinFn, TypedBuiltin};

/// A registered builtin.
#[derive(Clone)]
pub struct BuiltinEntry {
    /// The function that runs it.
    pub function: Arc<dyn ErasedFunction>,
    /// Its documentation, if it was registered with some.
    pub docs: Option<&'static str>,
    /// The names of its arguments, if it was registered with them.
    pub arg_names: &'static [&'static str],
}

impl fmt::Debug for BuiltinEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuiltinEntry")
            .field("function", &self.function)
            .field("docs", &self.docs)
            .field("arg_names", &self.arg_names)
            .finish()
    }
}

type Namespaces = hashbrown::HashMap<TypeId, hashbrown::HashMap<Cow<'static, str>, BuiltinEntry>>;

/// The builtins of every namespace, by name. A VM looks up each builtin here on its first call
/// (see [`QcVmConfig::builtin_namespace`](crate::QcVmConfig::builtin_namespace)).
///
/// Clones share the same builtins.
#[derive(Resource, Clone, Default)]
pub struct QcBuiltinRegistry(Arc<RwLock<Namespaces>>);

impl fmt::Debug for QcBuiltinRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let namespaces = self.0.read();
        f.debug_map()
            .entries(
                namespaces
                    .iter()
                    .map(|(namespace, builtins)| (namespace, builtins.keys().collect::<Vec<_>>())),
            )
            .finish()
    }
}

impl QcBuiltinRegistry {
    /// Registers `function` as the builtin `name` of namespace `namespace`, replacing any builtin
    /// with that name.
    pub fn insert(&self, namespace: TypeId, name: impl Into<Cow<'static, str>>, entry: BuiltinEntry) {
        self.0
            .write()
            .entry(namespace)
            .or_default()
            .insert(name.into(), entry);
    }

    /// The builtin `name` of namespace `namespace`.
    pub fn get_by_id(&self, namespace: TypeId, name: &str) -> Option<BuiltinEntry> {
        self.0.read().get(&namespace)?.get(name).cloned()
    }

    /// The builtin `name` of namespace `N`.
    pub fn get<N: 'static>(&self, name: &str) -> Option<BuiltinEntry> {
        self.get_by_id(TypeId::of::<N>(), name)
    }

    /// The builtins of namespace `N`, in no particular order.
    pub fn iter_namespace<N: 'static>(&self) -> Vec<(Cow<'static, str>, BuiltinEntry)> {
        self.0
            .read()
            .get(&TypeId::of::<N>())
            .map(|builtins| {
                builtins
                    .iter()
                    .map(|(name, entry)| (name.clone(), entry.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// Registers builtins in the namespace `N`, which is any type (usually a marker type for a kind of
/// VM, e.g. one for server QuakeC and one for client QuakeC).
///
/// Builtins are Rust functions or closures taking up to 8 arguments that implement
/// [`FromQcArg`](crate::FromQcArg) and returning something that implements
/// [`IntoQcValue`](crate::IntoQcValue). Builtins that need the world or the VM take a
/// `&mut QcCall` as their first argument. Builtins that don't (and whose arguments and return
/// value don't need the host, e.g. math and string builtins) are cheaper to call.
///
/// ```ignore
/// NamespaceBuilder::<ServerQc>::new_unregistered(world)
///     .register("fabs", |x: f32| x.abs())
///     .register("dprint", |msg: QcRest| bevy_log::debug!("{}", msg.concat_lossy()))
///     .register("spawn", |call: &mut QcCall| spawn_edict(call.world_mut()));
/// ```
pub struct NamespaceBuilder<'a, N> {
    /// The world that builtins are registered in.
    pub world: &'a mut World,
    registry: QcBuiltinRegistry,
    namespace: PhantomData<fn() -> N>,
}

impl<'a, N: 'static> NamespaceBuilder<'a, N> {
    /// A builder for the namespace `N` of the [`QcBuiltinRegistry`] of `world` (which is added if
    /// there isn't one).
    pub fn new_unregistered(world: &'a mut World) -> Self {
        let registry = world.get_resource_or_init::<QcBuiltinRegistry>().clone();
        Self {
            world,
            registry,
            namespace: PhantomData,
        }
    }

    /// Registers `function` as the builtin `name`.
    pub fn register<F, M>(&mut self, name: impl Into<Cow<'static, str>>, function: F) -> &mut Self
    where
        F: QcBuiltinFn<M>,
        M: 'static,
    {
        self.register_entry(name.into(), function, None, &[])
    }

    /// Registers `function` as the builtin `name`, with documentation.
    pub fn register_documented<F, M>(
        &mut self,
        name: impl Into<Cow<'static, str>>,
        function: F,
        docs: &'static str,
        arg_names: &'static [&'static str],
    ) -> &mut Self
    where
        F: QcBuiltinFn<M>,
        M: 'static,
    {
        self.register_entry(name.into(), function, Some(docs), arg_names)
    }

    /// Registers a host function that implements [`ErasedFunction`] itself as the builtin `name`.
    pub fn register_erased(
        &mut self,
        name: impl Into<Cow<'static, str>>,
        function: Arc<dyn ErasedFunction>,
    ) -> &mut Self {
        self.registry.insert(
            TypeId::of::<N>(),
            name,
            BuiltinEntry {
                function,
                docs: None,
                arg_names: &[],
            },
        );
        self
    }

    fn register_entry<F, M>(
        &mut self,
        name: Cow<'static, str>,
        function: F,
        docs: Option<&'static str>,
        arg_names: &'static [&'static str],
    ) -> &mut Self
    where
        F: QcBuiltinFn<M>,
        M: 'static,
    {
        let function = Arc::new(TypedBuiltin::new(name.clone(), function));
        self.registry.insert(
            TypeId::of::<N>(),
            name,
            BuiltinEntry {
                function,
                docs,
                arg_names,
            },
        );
        self
    }
}
