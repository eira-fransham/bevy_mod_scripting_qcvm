//! Loaded VMs.

use std::{any::TypeId, fmt, io::Cursor, sync::Arc};

use anyhow::Context as _;
use bevy_asset::{AssetEvent, AssetId, Assets};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    event::EntityEvent,
    message::MessageReader,
    query::With,
    system::{Commands, Query, Res},
    world::World,
};
use bevy_log::error;
use qcvm::{Function, FunctionIndex, QcDefs, QcVm};

use crate::{
    FromQcReturn, HostCtx, IntoQcArgs, QcBuiltinRegistry, QcFunction, QcLayout, QcProgs,
    QcProgsHandle, QcStorage, QcStorageComponent, QcVmConfig, QcWorldspawn, RemovedEntities,
    ArgContext,
    compile_cache::{QcCompileCache, prepare_vm},
};

/// The state of a loaded VM, shared by its [`QcVmInstance`]s.
pub(crate) struct QcVmShared {
    pub(crate) vm: QcVm,
    pub(crate) worldspawn: Entity,
    pub(crate) storage: Arc<dyn QcStorage>,
    pub(crate) layout: QcLayout,
    pub(crate) defs: Arc<dyn QcDefs>,
    pub(crate) namespace: TypeId,
    pub(crate) registry: QcBuiltinRegistry,
    pub(crate) removed_entities: RemovedEntities,
    /// Functions by name, so that calls by name don't intern the name.
    pub(crate) by_name: hashbrown::HashMap<Box<str>, FunctionIndex>,
    /// The asset it was loaded from, if it was loaded from an asset.
    pub(crate) progs: Option<AssetId<QcProgs>>,
}

/// A loaded QuakeC VM, on its worldspawn.
///
/// Reloading the VM replaces this component; calls that are running when it is replaced finish
/// with the VM they started with. Cloning is cheap.
#[derive(Component, Clone)]
pub struct QcVmInstance(pub(crate) Arc<QcVmShared>);

impl fmt::Debug for QcVmInstance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QcVmInstance")
            .field("worldspawn", &self.0.worldspawn)
            .field("progs", &self.0.progs)
            .finish_non_exhaustive()
    }
}

impl QcVmInstance {
    /// The VM.
    pub fn vm(&self) -> &QcVm {
        &self.0.vm
    }

    /// The worldspawn of the VM.
    pub fn worldspawn(&self) -> Entity {
        self.0.worldspawn
    }

    /// The fields and globals of the VM's `progs.dat`.
    pub fn layout(&self) -> &QcLayout {
        &self.0.layout
    }

    /// The storage of the VM.
    pub fn storage(&self) -> &Arc<dyn QcStorage> {
        &self.0.storage
    }

    /// The defs that the VM's `progs.dat` is compiled against.
    pub fn defs(&self) -> &Arc<dyn QcDefs> {
        &self.0.defs
    }

    /// The asset that the VM was loaded from, if it was loaded from an asset.
    pub fn progs(&self) -> Option<AssetId<QcProgs>> {
        self.0.progs
    }

    /// The function called `name` that the `progs.dat` defines, if there is one. If several
    /// functions have the name, this is the first.
    pub fn function(&self, name: &str) -> Option<QcFunction> {
        self.0.by_name.get(name).copied().map(QcFunction::from)
    }

    /// The definition of the global called `name` in the `progs.dat`, if it's stored in the VM
    /// rather than by the host (i.e. the defs don't cover it). These are globals that the
    /// `progs.dat` defines for itself, including engine extension globals.
    pub fn vm_global_def(&self, name: &str) -> Option<&qcvm::GlobalDef> {
        self.vm().global_defs().iter().find(|def| {
            def.name.as_bytes() == Some(name.as_bytes())
                && self.defs().global(def.offset, qcvm::Type::AnyScalar).is_none()
        })
    }

    /// The entity that a QuakeC entity reference refers to (worldspawn for `world`).
    pub fn entity(&self, entity: qcvm::EntityRef) -> Entity {
        self.0.entity(entity)
    }

    /// The QuakeC entity reference to `entity` (`world` for worldspawn).
    pub fn entity_ref(&self, entity: Entity) -> qcvm::EntityRef {
        self.0.entity_ref(entity)
    }

    /// Calls `function` with `args` in `world`, returning its result as `R`.
    pub fn call<R: FromQcReturn>(
        &self,
        world: &mut World,
        function: &QcFunction,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<R> {
        self.0.call(world, function, args)
    }
}

impl QcVmShared {
    /// See [`QcVmInstance::call`].
    pub(crate) fn call<R: FromQcReturn>(
        self: &Arc<Self>,
        world: &mut World,
        function: &QcFunction,
        args: impl IntoQcArgs,
    ) -> anyhow::Result<R> {
        HostCtx::scope(world, self, |host| {
            let args = args.into_qc_args(&ArgContext::new(Some(&host.reborrow())))?;
            let value = match function.as_function() {
                Function::Index(index) => self.vm.run(host, *index, args)?,
                Function::Host(function) => self.vm.run_dynamic(host, &**function, args)?,
            };
            R::from_return(&value, host)
        })
    }
}

/// Triggered on a worldspawn when its VM has been loaded (or reloaded), before any QuakeC runs.
#[derive(EntityEvent, Debug, Clone)]
pub struct QcVmLoaded {
    /// The worldspawn.
    pub entity: Entity,
}

/// Why the VM of a worldspawn failed to load. It is removed when the VM loads.
#[derive(Component, Debug, Clone)]
pub struct QcVmLoadError {
    /// The asset that failed to load, if it was loaded from an asset.
    pub progs: Option<AssetId<QcProgs>>,
    /// The error.
    pub message: String,
}

/// Loads the VM of `worldspawn` from the contents of a `progs.dat`, replacing any VM it has.
///
/// `worldspawn` must have a [`QcVmConfig`] and a [`QcStorageComponent`]. This is done
/// automatically for worldspawns with a [`QcProgsHandle`], when the asset is loaded or changes.
pub fn load_vm(world: &mut World, worldspawn: Entity, progs: &[u8]) -> anyhow::Result<()> {
    load_vm_from(world, worldspawn, progs, None)
}

fn load_vm_from(
    world: &mut World,
    worldspawn: Entity,
    bytes: &[u8],
    progs: Option<AssetId<QcProgs>>,
) -> anyhow::Result<()> {
    let entity = world
        .get_entity(worldspawn)
        .with_context(|| format!("No worldspawn {worldspawn}"))?;
    let config = entity
        .get::<QcVmConfig>()
        .with_context(|| format!("Worldspawn {worldspawn} has no `QcVmConfig`"))?
        .clone();
    let storage = entity
        .get::<QcStorageComponent>()
        .with_context(|| format!("Worldspawn {worldspawn} has no `QcStorageComponent`"))?
        .0
        .clone();
    let registry = world.get_resource_or_init::<QcBuiltinRegistry>().clone();
    let cache = world.get_resource::<QcCompileCache>().cloned();

    let mut options = config.options.clone();
    options.cache_builtins = true;
    let mut vm = QcVm::load_with_options(Cursor::new(bytes), &*config.defs, options)?;
    let layout = QcLayout::new(&mut vm, &*config.defs, config.host_globals, worldspawn);
    prepare_vm(
        &vm,
        cache
            .as_ref()
            .map(|cache| (cache, QcCompileCache::key(bytes))),
    );

    let mut by_name = hashbrown::HashMap::new();
    for def in vm.functions().iter() {
        if let Some(name) = def.name.to_string_lossy() {
            by_name
                .entry(Box::<str>::from(name))
                .or_insert(FunctionIndex(def.index));
        }
    }

    storage.bind(world, &layout)?;

    let instance = QcVmInstance(Arc::new(QcVmShared {
        vm,
        worldspawn,
        storage,
        layout,
        defs: config.defs.clone(),
        namespace: config.builtin_namespace,
        registry,
        removed_entities: config.removed_entities,
        by_name,
        progs,
    }));
    world
        .entity_mut(worldspawn)
        .insert((instance, QcWorldspawn))
        .remove::<QcVmLoadError>();
    world.trigger(QcVmLoaded { entity: worldspawn });
    Ok(())
}

/// A worldspawn that loads its VM from an asset.
type ProgsVm = (
    Entity,
    &'static QcProgsHandle,
    Option<&'static QcVmInstance>,
    Option<&'static QcVmLoadError>,
);

/// Loads the VMs of worldspawns whose [`QcProgsHandle`] has loaded, changed or been modified.
pub(crate) fn load_progs(
    mut events: MessageReader<AssetEvent<QcProgs>>,
    assets: Res<Assets<QcProgs>>,
    vms: Query<ProgsVm, (With<QcVmConfig>, With<QcStorageComponent>)>,
    mut commands: Commands,
) {
    let modified: hashbrown::HashSet<AssetId<QcProgs>> = events
        .read()
        .filter_map(|event| match event {
            AssetEvent::Modified { id } => Some(*id),
            _ => None,
        })
        .collect();

    for (worldspawn, handle, instance, error) in vms.iter() {
        let id = handle.0.id();
        let loaded = instance.and_then(QcVmInstance::progs) == Some(id);
        let failed = error.is_some_and(|error| error.progs == Some(id));
        if (loaded || failed) && !modified.contains(&id) {
            continue;
        }
        let Some(progs) = assets.get(id) else {
            continue;
        };

        let bytes = progs.bytes.clone();
        commands.queue(move |world: &mut World| {
            if let Err(e) = load_vm_from(world, worldspawn, &bytes, Some(id)) {
                error!("Failed to load the QuakeC VM of {worldspawn}: {e:#}");
                if let Ok(mut entity) = world.get_entity_mut(worldspawn) {
                    entity.insert(QcVmLoadError {
                        progs: Some(id),
                        message: format!("{e:#}"),
                    });
                }
            }
        });
    }
}
