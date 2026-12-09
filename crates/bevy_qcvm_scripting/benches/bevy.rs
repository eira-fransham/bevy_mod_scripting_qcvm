//! The benchmarks of the workspace's `benches/bevy.rs` (which runs QuakeC through
//! `bevy_mod_scripting_qcvm`), with `bevy_qcvm_scripting`, to compare the two.
//!
//! Uses `crates/qcvm/benches/fixtures/bench.qc`. `self` and `time` are host globals, and entity
//! fields are stored in a component, by offset, as a real host would.

use std::{hint::black_box, num::NonZero, sync::Arc};

use bevy_ecs::{component::Component, entity::Entity, resource::Resource, world::World};
use bevy_qcvm_scripting::{
    NamespaceBuilder, QcEntity, QcLayout, QcOwnedBy, QcStorage, QcStorageComponent, QcString,
    QcVmConfig, QcVmExt, QcWorldspawn, StorageResult, Value, load_vm,
    qcvm::{self, BuiltinListDefs, Type, userdata::AddrError},
};
use criterion::{Criterion, criterion_group, criterion_main};
use parking_lot::RwLock;

const PROGS: &[u8] = include_bytes!("../../qcvm/benches/fixtures/bench.dat");

/// The namespace that builtins are registered in.
struct Builtins;

/// The fields of an entity, by scalar offset.
#[derive(Component, Default)]
struct Fields(Vec<Value>);

/// The entity that `self` refers to.
#[derive(Resource)]
struct SelfEntity(Entity);

/// The offsets of the host globals, from `bind`.
#[derive(Default)]
struct BenchStorage {
    globals: RwLock<(u16, u16)>,
}

fn scalars(value: Value) -> impl Iterator<Item = Value> {
    let (array, len) = match value {
        Value::Vector(v) => (v.to_array().map(Value::Float), 3),
        other => ([other, Value::Void, Value::Void], 1),
    };
    array.into_iter().take(len)
}

impl QcStorage for BenchStorage {
    fn bind(&self, world: &mut World, layout: &QcLayout) -> anyhow::Result<()> {
        let offset = |name: &str| {
            layout
                .host_globals()
                .iter()
                .find(|global| &*global.name == name)
                .unwrap()
                .offset
        };
        *self.globals.write() = (offset("self"), offset("time"));

        let mut fields = vec![Value::Void; layout.field_offsets()];
        let mut set = |name: &str, value: Value| {
            let def = layout.field_defs().iter().find(|def| &*def.name == name).unwrap();
            for (i, scalar) in scalars(value).enumerate() {
                fields[usize::from(def.offset) + i] = scalar;
            }
        };
        set("health", Value::Float(100.));
        set("velocity", Value::Vector([1., 2., 3.].into()));
        set("origin", Value::Vector([0.; 3].into()));
        set("nextthink", Value::Float(0.));
        set("classname", Value::String(QcString::from("player")));
        let player = world.resource::<SelfEntity>().0;
        world.entity_mut(player).insert(Fields(fields));
        Ok(())
    }

    fn get_field(
        &self,
        world: &World,
        entity: Entity,
        offset: u16,
        ty: Type,
    ) -> StorageResult<Value> {
        let fields = &world.get::<Fields>(entity).ok_or(AddrError::OutOfRange)?.0;
        let get = |offset: u16, ty: Type| {
            fields
                .get(usize::from(offset))
                .cloned()
                .unwrap_or(Value::zero(ty))
                .or_zero(ty)
        };
        Ok(match ty {
            Type::Vector => {
                let [x, y, z] =
                    [0, 1, 2].map(|i| f32::try_from(get(offset + i, Type::Float)).unwrap_or(0.));
                Value::Vector([x, y, z].into())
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
        let mut fields = world.get_mut::<Fields>(entity).ok_or(AddrError::OutOfRange)?;
        for (i, scalar) in scalars(value).enumerate() {
            let index = usize::from(offset) + i;
            if fields.0.len() <= index {
                fields.0.resize(index + 1, Value::Void);
            }
            fields.0[index] = scalar;
        }
        Ok(())
    }

    fn get_global(&self, world: &World, offset: u16, _ty: Type) -> StorageResult<Value> {
        let (self_, time) = *self.globals.read();
        if offset == self_ {
            let entity = world.resource::<SelfEntity>().0;
            Ok(Value::Entity(NonZero::new(entity.to_bits())))
        } else if offset == time {
            Ok(Value::Float(1.))
        } else {
            Err(AddrError::OutOfRange)
        }
    }

    fn set_global(&self, _world: &mut World, _offset: u16, _value: Value) -> StorageResult<()> {
        Err(AddrError::OutOfRange)
    }
}

fn setup(backend: qcvm::Backend) -> (World, Entity) {
    let mut world = World::new();
    NamespaceBuilder::<Builtins>::new_unregistered(&mut world).register("fabs", |x: f32| x.abs());

    let worldspawn = world.spawn(QcWorldspawn).id();
    let player = world.spawn((QcEntity, QcOwnedBy(worldspawn))).id();
    world.insert_resource(SelfEntity(player));

    // Defs that know nothing (and accept any CRC): `self` and `time` are configured as host
    // globals instead.
    let config = QcVmConfig::new::<Builtins>(Arc::new(BuiltinListDefs(&[])))
        .with_options(qcvm::VmOptions {
            backend,
            ..Default::default()
        })
        .with_host_globals(&["self", "time"]);
    world
        .entity_mut(worldspawn)
        .insert((config, QcStorageComponent::new(BenchStorage::default())));
    load_vm(&mut world, worldspawn, PROGS).unwrap();
    (world, worldspawn)
}

fn benches(c: &mut Criterion) {
    let mut backends = vec![("", qcvm::Backend::Interpreter)];
    if cfg!(feature = "jit") {
        backends.push((" (jit)", qcvm::Backend::Jit));
    }

    for (suffix, backend) in backends {
        let (mut world, worldspawn) = setup(backend);
        let instance = world.entity_mut(worldspawn).qc_instance().unwrap();
        let think = instance.function("bench_think").unwrap();
        let fib = instance.function("fib").unwrap();
        let tiny = instance.function("tiny").unwrap();

        c.bench_function(&format!("monomorphic think{suffix}"), |b| {
            b.iter(|| world.entity_mut(worldspawn).call::<()>(think.clone(), ()).unwrap())
        });

        c.bench_function(&format!("monomorphic fib(15){suffix}"), |b| {
            b.iter(|| {
                world
                    .entity_mut(worldspawn)
                    .call::<f32>(fib.clone(), (black_box(15.),))
                    .unwrap()
            })
        });

        c.bench_function(&format!("monomorphic 72 tiny runs{suffix}"), |b| {
            b.iter(|| {
                for _ in 0..72 {
                    black_box(world.entity_mut(worldspawn).call::<f32>(tiny.clone(), ()).unwrap());
                }
            })
        });

        // Calls by name, as hosts usually run entry points.
        c.bench_function(&format!("monomorphic 72 tiny calls by name{suffix}"), |b| {
            b.iter(|| {
                for _ in 0..72 {
                    black_box(world.entity_mut(worldspawn).call_named::<f32>("tiny", ()).unwrap());
                }
            })
        });
    }
}

criterion_group!(bevy_benches, benches);
criterion_main!(bevy_benches);
