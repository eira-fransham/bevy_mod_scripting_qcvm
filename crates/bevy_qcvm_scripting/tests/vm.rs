//! End-to-end tests, using `fixtures/test.qc` compiled with `fteqcc -O0`.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use bevy_ecs::{entity::Entity, observer::On, resource::Resource, system::ResMut, world::World};
use bevy_math::Vec3;
use bevy_qcvm_scripting::{
    MaybeRemoved, NamespaceBuilder, QcCall, QcEntity, QcFunction, QcLayout, QcOwnedBy, QcRest,
    QcStorage, QcStorageComponent, QcStr, QcString, QcVmConfig, QcVmInstance, QcVmLoaded,
    QcVmExt, QcWorldspawn, RemovedEntities, StorageResult, Value, load_vm,
    qcvm::{self, BuiltinListDefs, Type, userdata::AddrError},
};
use parking_lot::Mutex;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The fixture's bytecode. This checks that `test.dat` isn't older than `test.qc`, which catches
/// forgetting to recompile after editing it.
fn progs() -> Vec<u8> {
    let modified = |name| {
        std::fs::metadata(fixture(name))
            .and_then(|meta| meta.modified())
            .unwrap_or_else(|e| panic!("Couldn't get the modification time of {name}: {e}"))
    };
    assert!(
        modified("test.dat") >= modified("test.qc"),
        "tests/fixtures/test.dat is older than tests/fixtures/test.qc: recompile it by running \
         `fteqcc -O0` in tests/fixtures"
    );
    std::fs::read(fixture("test.dat")).unwrap()
}

/// The backends to test with.
fn backends() -> Vec<qcvm::Backend> {
    let mut out = vec![qcvm::Backend::Interpreter];
    if cfg!(feature = "jit") {
        out.push(qcvm::Backend::Jit);
    }
    out
}

/// Fields and host globals in hash maps, by scalar offset.
#[derive(Default)]
struct TestStorage {
    fields: Mutex<hashbrown::HashMap<(Entity, u16), Value>>,
    globals: Mutex<hashbrown::HashMap<u16, Value>>,
    /// The scalar offsets of the host globals, from `bind`.
    host_globals: Mutex<hashbrown::HashSet<u16>>,
    states: Mutex<Vec<(f32, QcFunction)>>,
    binds: Mutex<usize>,
}

fn scalars(value: Value) -> Vec<Value> {
    match value {
        Value::Vector(v) => v.to_array().map(Value::Float).to_vec(),
        other => vec![other],
    }
}

fn check_entity(world: &World, entity: Entity) -> StorageResult<()> {
    match world.get_entity(entity) {
        Ok(_) => Ok(()),
        Err(e) => Err(AddrError::Other {
            error: anyhow::format_err!("{e}"),
        }),
    }
}

impl QcStorage for TestStorage {
    fn bind(&self, _world: &mut World, layout: &QcLayout) -> anyhow::Result<()> {
        *self.binds.lock() += 1;
        let mut host_globals = self.host_globals.lock();
        host_globals.clear();
        for global in layout.host_globals() {
            let width = if global.type_ == Type::Vector { 3 } else { 1 };
            host_globals.extend((0..width).map(|i| global.offset + i));
        }
        Ok(())
    }

    fn get_field(
        &self,
        world: &World,
        entity: Entity,
        offset: u16,
        ty: Type,
    ) -> StorageResult<Value> {
        check_entity(world, entity)?;
        let fields = self.fields.lock();
        let get = |offset: u16, ty: Type| {
            fields
                .get(&(entity, offset))
                .cloned()
                .unwrap_or(Value::zero(ty))
        };
        Ok(match ty {
            Type::Vector => {
                let [x, y, z] = [0, 1, 2].map(|i| f32::try_from(get(offset + i, Type::Float)).unwrap());
                Value::Vector(Vec3::new(x, y, z))
            }
            ty => get(offset, ty),
        })
    }

    fn set_field(
        &self,
        world: &mut World,
        entity: Entity,
        offset: u16,
        value: Value,
    ) -> StorageResult<()> {
        check_entity(world, entity)?;
        let mut fields = self.fields.lock();
        for (i, scalar) in scalars(value).into_iter().enumerate() {
            fields.insert((entity, offset + i as u16), scalar);
        }
        Ok(())
    }

    fn get_global(&self, _world: &World, offset: u16, ty: Type) -> StorageResult<Value> {
        if !self.host_globals.lock().contains(&offset) {
            return Err(AddrError::OutOfRange);
        }
        Ok(self
            .globals
            .lock()
            .get(&offset)
            .cloned()
            .unwrap_or(Value::zero(ty)))
    }

    fn set_global(&self, _world: &mut World, offset: u16, value: Value) -> StorageResult<()> {
        if !self.host_globals.lock().contains(&offset) {
            return Err(AddrError::OutOfRange);
        }
        let mut globals = self.globals.lock();
        for (i, scalar) in scalars(value).into_iter().enumerate() {
            globals.insert(offset + i as u16, scalar);
        }
        Ok(())
    }

    fn state(&self, _world: &mut World, frame: f32, think: QcFunction) -> anyhow::Result<()> {
        self.states.lock().push((frame, think));
        Ok(())
    }
}

/// The namespace of the tests' builtins.
struct TestNs;

/// Another namespace, where `add` multiplies.
struct OtherNs;

/// Strings passed to `record_strings`.
#[derive(Resource, Default)]
struct Recorded(Vec<String>);

/// How many times a VM was loaded.
#[derive(Resource, Default)]
struct Loads(usize);

fn health_offset(call: &QcCall) -> u16 {
    call.instance()
        .layout()
        .field_defs()
        .iter()
        .find(|def| &*def.name == "health")
        .unwrap()
        .offset
}

fn register(world: &mut World) {
    NamespaceBuilder::<TestNs>::new_unregistered(world)
        .register("add", |a: f32, b: f32| a + b)
        .register(
            "record_strings",
            |call: &mut QcCall, a: QcStr, b: QcStr, c: QcStr| {
                let strings = [a, b, c].map(|s| s.to_str_lossy().into_owned());
                call.world_mut().resource_mut::<Recorded>().0.extend(strings);
            },
        )
        .register("count_args", |rest: QcRest| rest.len() as f32)
        .register("concat", |rest: QcRest| rest.concat_lossy())
        .register("spawn", |call: &mut QcCall| {
            let worldspawn = call.worldspawn();
            call.world_mut().spawn((QcEntity, QcOwnedBy(worldspawn))).id()
        })
        .register("remove", |call: &mut QcCall, entity: Entity| {
            call.world_mut().despawn(entity);
        })
        .register("double_vec", |v: Vec3| v * 2.)
        .register("entity_health", |call: &mut QcCall, entity: Entity| {
            let offset = health_offset(call);
            let storage = call.storage_as::<TestStorage>()?;
            storage.get_field(call.world(), entity, offset, Type::Float).map_err(|e| match e {
                AddrError::OutOfRange => anyhow::format_err!("no health"),
                AddrError::Other { error } => error,
            })
        })
        .register("callback", |call: &mut QcCall, f: QcFunction, x: f32| {
            call.call::<()>(f, (x,))
        })
        .register("maybe_removed", |_entity: MaybeRemoved| 42.)
        .register("host_reenter", |call: &mut QcCall, x: f32| {
            let worldspawn = call.worldspawn();
            call.world_mut()
                .entity_mut(worldspawn)
                .call_named::<f32>("double_it", (x,))
        })
        .register("ftos", |f: f32| f.to_string())
        .register("foreign", |call: &mut QcCall| call.world_mut().spawn(QcEntity).id());

    NamespaceBuilder::<OtherNs>::new_unregistered(world).register("add", |a: f32, b: f32| a * b);
}

fn spawn_vm<N: 'static>(
    world: &mut World,
    backend: qcvm::Backend,
    removed: RemovedEntities,
) -> Entity {
    let config = QcVmConfig::new::<N>(Arc::new(BuiltinListDefs(&[])))
        .with_options(qcvm::VmOptions {
            backend,
            cache_host_access: true,
            ..Default::default()
        })
        .with_host_globals(&["self", "time"])
        .with_removed_entities(removed);
    let worldspawn = world
        .spawn((
            QcWorldspawn,
            config,
            QcStorageComponent::new(TestStorage::default()),
        ))
        .id();
    load_vm(world, worldspawn, &progs()).unwrap();
    worldspawn
}

fn setup(backend: qcvm::Backend, removed: RemovedEntities) -> (World, Entity) {
    let mut world = World::new();
    world.init_resource::<Recorded>();
    world.init_resource::<Loads>();
    world.add_observer(|_: On<QcVmLoaded>, mut loads: ResMut<Loads>| loads.0 += 1);
    register(&mut world);
    let worldspawn = spawn_vm::<TestNs>(&mut world, backend, removed);
    (world, worldspawn)
}

fn storage(world: &World, worldspawn: Entity) -> &TestStorage {
    world
        .get::<QcVmInstance>(worldspawn)
        .unwrap()
        .storage()
        .downcast_ref::<TestStorage>()
        .unwrap()
}

/// Sets the host global `name`.
fn set_global(world: &mut World, worldspawn: Entity, name: &str, value: Value) {
    let instance = world.get::<QcVmInstance>(worldspawn).unwrap().clone();
    let offset = instance
        .layout()
        .host_globals()
        .iter()
        .find(|global| &*global.name == name)
        .unwrap()
        .offset;
    storage(world, worldspawn).globals.lock().insert(offset, value);
}

#[test]
fn pure_builtins() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        let mut qc = world.entity_mut(ws);
        assert_eq!(qc.call_named::<f32>("test_add", ()).unwrap(), 5.);
        assert_eq!(
            qc.call_named::<Vec3>("test_double_vec", ()).unwrap(),
            Vec3::new(2., 4., 6.)
        );
    }
}

#[test]
fn strings_are_borrowed_and_returned() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        world.entity_mut(ws).call_named::<()>("test_strings", ()).unwrap();
        assert_eq!(world.resource::<Recorded>().0, ["hello", "4", ""]);
        assert_eq!(
            world.entity_mut(ws).call_named::<QcString>("test_concat", ()).unwrap(),
            QcString::from("abc")
        );
    }
}

#[test]
fn rest_arguments_count_what_was_passed() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        assert_eq!(
            world.entity_mut(ws).call_named::<f32>("test_count_args", ()).unwrap(),
            3.
        );
    }
}

#[test]
fn fields_and_host_globals_go_through_the_storage() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        let ent = world.spawn((QcEntity, QcOwnedBy(ws))).id();
        let ent_ref = world.get::<QcVmInstance>(ws).unwrap().entity_ref(ent);
        set_global(&mut world, ws, "self", Value::Entity(ent_ref));
        set_global(&mut world, ws, "time", Value::Float(100.));

        let result = world.entity_mut(ws).call_named::<f32>("test_fields", ()).unwrap();
        assert_eq!(result, 10. + 5. + 100.);

        // The stores reached the storage.
        let health = world
            .entity_mut(ws)
            .call_named::<f32>("health_of", (ent,))
            .unwrap();
        assert_eq!(health, 10.);
        let fields = storage(&world, ws).fields.lock();
        let mut origin: Vec<f32> = fields
            .iter()
            .filter(|((e, _), v)| *e == ent && **v != Value::Float(10.))
            .map(|(_, v)| f32::try_from(v.clone()).unwrap())
            .collect();
        origin.sort_by(f32::total_cmp);
        assert_eq!(origin, [1., 3., 5.]);
    }
}

#[test]
fn builtins_use_the_world() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        assert_eq!(world.entity_mut(ws).call_named::<f32>("test_spawn", ()).unwrap(), 5.);
        let owned = world.get::<bevy_qcvm_scripting::QcVmEntities>(ws).unwrap();
        assert_eq!(owned.iter().count(), 1);
    }
}

#[test]
fn builtins_call_back_into_quakec() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        world.entity_mut(ws).call_named::<()>("test_callback", ()).unwrap();
        assert_eq!(world.entity_mut(ws).call_named::<f32>("get_last", ()).unwrap(), 7.);

        // Through the world, as engine code called from a builtin would.
        assert_eq!(
            world.entity_mut(ws).call_named::<f32>("test_reenter", (4.,)).unwrap(),
            9.
        );
    }
}

#[test]
fn removed_entities_read_as_zero() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Zero);
        // `entity_health` isn't run, `maybe_removed` is, and the field reads as zero.
        assert_eq!(
            world.entity_mut(ws).call_named::<f32>("test_removed", ()).unwrap(),
            42.
        );
    }
}

#[test]
fn removed_entities_are_errors_by_default() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        assert!(world.entity_mut(ws).call_named::<f32>("test_removed", ()).is_err());
    }
}

#[test]
fn entities_of_other_vms_are_rejected() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        let error = world
            .entity_mut(ws)
            .call_named::<Entity>("test_foreign", ())
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("different QuakeC VM"),
            "{error:#}"
        );
    }
}

#[test]
fn state_goes_to_the_storage() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        let ent = world.spawn((QcEntity, QcOwnedBy(ws))).id();
        let ent_ref = world.get::<QcVmInstance>(ws).unwrap().entity_ref(ent);
        set_global(&mut world, ws, "self", Value::Entity(ent_ref));
        world.entity_mut(ws).call_named::<()>("frame1", ()).unwrap();

        let frame2 = world
            .get::<QcVmInstance>(ws)
            .unwrap()
            .function("frame2")
            .unwrap();
        assert_eq!(*storage(&world, ws).states.lock(), [(1., frame2)]);
    }
}

#[test]
fn functions_are_values() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        let instance = world.get::<QcVmInstance>(ws).unwrap().clone();
        let double_it = instance.function("double_it").unwrap();
        assert_eq!(
            double_it.name(instance.vm()),
            Some(QcString::from("double_it"))
        );
        assert_eq!(world.entity_mut(ws).call::<f32>(double_it, (21.,)).unwrap(), 42.);
        assert!(world.entity_mut(ws).try_call_named::<f32>("missing", ()).unwrap().is_none());
        assert!(world.entity_mut(ws).call_named::<f32>("missing", ()).is_err());
    }
}

#[test]
fn reloading_replaces_the_vm() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        let before = world.get::<QcVmInstance>(ws).unwrap().clone();
        load_vm(&mut world, ws, &progs()).unwrap();
        let after = world.get::<QcVmInstance>(ws).unwrap().clone();

        assert!(!std::ptr::eq(before.vm(), after.vm()));
        assert_eq!(world.resource::<Loads>().0, 2);
        assert_eq!(*storage(&world, ws).binds.lock(), 2, "the storage is bound again");
        assert_eq!(world.entity_mut(ws).call_named::<f32>("test_add", ()).unwrap(), 5.);
    }
}

#[test]
fn namespaces_are_separate() {
    for backend in backends() {
        let (mut world, ws) = setup(backend, RemovedEntities::Error);
        let other = spawn_vm::<OtherNs>(&mut world, backend, RemovedEntities::Error);
        assert_eq!(world.entity_mut(ws).call_named::<f32>("test_add", ()).unwrap(), 5.);
        assert_eq!(world.entity_mut(other).call_named::<f32>("test_add", ()).unwrap(), 6.);
        // `OtherNs` has no `ftos`.
        assert!(world.entity_mut(other).call_named::<()>("test_strings", ()).is_err());
    }
}

/// With `AssetPlugin`, a worldspawn with a `QcProgsHandle` loads its VM once the asset is loaded,
/// and again when it changes.
#[test]
fn vms_load_from_assets() {
    use bevy_app::{App, TaskPoolPlugin};
    use bevy_asset::{AssetPlugin, Assets};
    use bevy_qcvm_scripting::{QcProgs, QcProgsHandle, QcScriptingPlugin};

    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AssetPlugin::default(), QcScriptingPlugin));
    app.init_resource::<Loads>();
    app.world_mut()
        .add_observer(|_: On<QcVmLoaded>, mut loads: ResMut<Loads>| loads.0 += 1);
    register(app.world_mut());

    let handle = app
        .world_mut()
        .resource_mut::<Assets<QcProgs>>()
        .add(QcProgs::new(progs()));
    let config = QcVmConfig::new::<TestNs>(Arc::new(BuiltinListDefs(&[])));
    let ws = app
        .world_mut()
        .spawn((
            QcWorldspawn,
            config,
            QcStorageComponent::new(TestStorage::default()),
            QcProgsHandle(handle.clone()),
        ))
        .id();

    app.update();
    assert_eq!(app.world().resource::<Loads>().0, 1);
    assert_eq!(
        app.world_mut().entity_mut(ws).call_named::<f32>("test_add", ()).unwrap(),
        5.
    );

    // Nothing changed, so it isn't loaded again.
    app.update();
    assert_eq!(app.world().resource::<Loads>().0, 1);

    // Modifying the asset reloads it.
    {
        let mut assets = app.world_mut().resource_mut::<Assets<QcProgs>>();
        let mut asset = assets.get_mut(&handle).unwrap();
        asset.bytes = progs().into();
    }
    app.update();
    app.update();
    assert_eq!(app.world().resource::<Loads>().0, 2);
}
