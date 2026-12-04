//! Benchmarks of QuakeC running through `bevy_mod_scripting`, including the host side of globals,
//! entity fields and builtins.
//!
//! Uses `crates/qcvm/benches/fixtures/bench.qc`. `self` and `time` are host globals and entity
//! fields are stored in a component, accessed through `bevy_mod_scripting`'s magic functions, as a
//! real host would.

use std::{borrow::Cow, collections::HashMap, hint::black_box, sync::Arc};

use bevy_ecs::{component::Component, entity::Entity, resource::Resource};
use bevy_mod_scripting_bindings::{
    AppScriptFunctionRegistry, CurrentScriptAttachment, FunctionCallContext, InteropError,
    MagicFunctions, NamespaceBuilder, ReflectBase, ReflectReference, ScriptValue, WorldAccessGuard,
    WorldExtensions, WorldGuard,
};
use bevy_mod_scripting_qcvm::{QcEntity, QcScriptingPlugin, QcVmConfig, QcVmContext, QcWorldspawn};
use bevy_mod_scripting_script::ScriptAttachment;
use criterion::{Criterion, criterion_group, criterion_main};
use qcvm::{ErasedAddrInfo, ErasedDefs, QcString, Type};

const PROGS: &[u8] = include_bytes!("../crates/qcvm/benches/fixtures/bench.dat");

/// Defs that know nothing: `self` and `time` are configured as host globals instead.
struct NoDefs(i32);

impl ErasedDefs for NoDefs {
    fn crc(&self) -> i32 {
        self.0
    }
    fn global(&self, _: u16, _: Type) -> Option<ErasedAddrInfo> {
        None
    }
    fn global_by_name(&self, _: &str) -> Option<ErasedAddrInfo> {
        None
    }
    fn globals(&self) -> Vec<ErasedAddrInfo> {
        Vec::new()
    }
    fn field(&self, _: u16, _: Type) -> Option<ErasedAddrInfo> {
        None
    }
    fn field_by_name(&self, _: &str) -> Option<ErasedAddrInfo> {
        None
    }
    fn builtin_name(&self, _: u32) -> Option<&'static str> {
        None
    }
}

/// The namespace that builtins are registered in.
struct Builtins;

/// The fields of an entity (or the globals, on worldspawn), by name.
#[derive(Component, Default)]
struct Fields(HashMap<Cow<'static, str>, ScriptValue>);

/// The entity that `self` refers to.
#[derive(Resource)]
struct SelfEntity(Entity);

fn component_entity(reference: &ReflectReference) -> Option<Entity> {
    match *reference.base.base_id() {
        ReflectBase::Component(entity, _) => Some(entity),
        _ => None,
    }
}

fn get(
    ctx: FunctionCallContext,
    reference: ReflectReference,
    key: ScriptValue,
) -> Result<ScriptValue, InteropError> {
    let (Some(entity), ScriptValue::String(name)) = (component_entity(&reference), &key) else {
        return MagicFunctions::default_get(ctx, reference, key);
    };
    let world = ctx.world()?;
    if name == "self" {
        let entity = world.with_world_access(|w| w.resource::<SelfEntity>().0)?;
        return Ok(ScriptValue::Reference(
            ReflectReference::new_component_ref::<QcEntity>(entity, world)?,
        ));
    }

    Ok(world.with_world_access(|w| {
        w.get::<Fields>(entity)
            .and_then(|fields| fields.0.get(&**name).cloned())
            .unwrap_or(ScriptValue::Unit)
    })?)
}

fn set(
    ctx: FunctionCallContext,
    reference: ReflectReference,
    key: ScriptValue,
    value: ScriptValue,
) -> Result<(), InteropError> {
    let (Some(entity), ScriptValue::String(name)) = (component_entity(&reference), &key) else {
        return MagicFunctions::default_set(ctx, reference, key, value);
    };
    ctx.world()?.with_world_mut_access(|w| {
        w.get_mut::<Fields>(entity)
            .unwrap()
            .0
            .insert(name.clone(), value);
    })?;
    Ok(())
}

fn setup() -> (bevy_app::App, QcVmContext, ScriptAttachment) {
    let mut app = bevy_app::App::new();
    app.add_plugins((
        bevy_asset::AssetPlugin::default(),
        bevy_mod_scripting_core::BMSScriptingInfrastructurePlugin::default(),
        QcScriptingPlugin::default(),
    ));
    app.finish();
    app.cleanup();

    let world = app.world_mut();
    {
        let mut registry = world.resource_mut::<AppScriptFunctionRegistry>();
        let mut registry = registry.write();
        registry.magic_functions.get = get;
        registry.magic_functions.set = set;
    }
    NamespaceBuilder::<Builtins>::new_unregistered(world).register("fabs", |x: f32| x.abs());

    let worldspawn = world
        .spawn((QcWorldspawn, QcEntity, Fields::default()))
        .id();
    world
        .get_mut::<Fields>(worldspawn)
        .unwrap()
        .0
        .insert("time".into(), ScriptValue::Float(1.));

    let mut fields = Fields::default();
    fields.0.insert("health".into(), ScriptValue::Float(100.));
    fields.0.insert(
        "velocity".into(),
        ScriptValue::List([1., 2., 3.].map(ScriptValue::Float).into()),
    );
    fields.0.insert(
        "origin".into(),
        ScriptValue::List([0., 0., 0.].map(ScriptValue::Float).into()),
    );
    fields.0.insert("nextthink".into(), ScriptValue::Float(0.));
    fields
        .0
        .insert("classname".into(), ScriptValue::String("player".into()));
    let player = world
        .spawn((
            QcEntity,
            fields,
            bevy_mod_scripting_qcvm::QcOwnedBy(worldspawn),
        ))
        .id();
    world.insert_resource(SelfEntity(player));

    let crc = i32::from_le_bytes(PROGS[4..8].try_into().unwrap());
    let defs: &'static NoDefs = Box::leak(Box::new(NoDefs(crc)));
    let config = QcVmConfig::new::<Builtins>(defs).with_host_globals(&["self", "time"]);
    let vm =
        qcvm::QcVm::load_with_defs(std::io::Cursor::new(PROGS), defs, Default::default()).unwrap();
    let mut context = QcVmContext::new(vm, worldspawn, &config);

    // Also register the context with `bevy_mod_scripting`, to run callbacks through its handler.
    let attachment = ScriptAttachment::EntityScript(worldspawn, bevy_asset::Handle::default());
    context.attachment = Some(attachment.clone());
    world
        .resource::<bevy_mod_scripting_core::script::ScriptContexts<QcScriptingPlugin>>()
        .write()
        .insert(
            attachment.clone(),
            Arc::new(parking_lot::Mutex::new(context.clone())).into(),
        )
        .unwrap();

    (app, context, attachment)
}

fn benches(c: &mut Criterion) {
    let (mut app, context, attachment) = setup();
    let world = app.world_mut();

    let think = QcString::from_str("bench_think");
    c.bench_function("bevy think", |b| {
        b.iter(|| {
            context
                .call_with_world::<()>(world, think.clone(), ())
                .unwrap()
        })
    });

    let fib = QcString::from_str("fib");
    c.bench_function("bevy fib(15)", |b| {
        b.iter(|| {
            context
                .call_with_world::<f32>(world, fib.clone(), (black_box(15.),))
                .unwrap()
        })
    });

    let tiny = QcString::from_str("tiny");
    c.bench_function("bevy 72 tiny runs", |b| {
        b.iter(|| {
            for _ in 0..72 {
                black_box(
                    context
                        .call_with_world::<f32>(world, tiny.clone(), ())
                        .unwrap(),
                );
            }
        })
    });

    // The way hosts normally run QuakeC: callbacks through `bevy_mod_scripting`'s handler.
    let recipients = bevy_mod_scripting_script::Recipients::from(attachment);
    c.bench_function("bevy 72 tiny callbacks", |b| {
        b.iter(|| {
            let cache = <WorldGuard<'_> as WorldExtensions>::setup_cache(
                world,
                CurrentScriptAttachment::empty(),
            );
            let guard = WorldAccessGuard::new_exclusive(world, cache);
            let runners = guard.script_callback_runners().clone();
            for _ in 0..72 {
                black_box(
                    runners
                        .run(guard.clone(), &recipients, "tiny", vec![])
                        .unwrap(),
                );
            }
        })
    });
}

criterion_group!(bevy_benches, benches);
criterion_main!(bevy_benches);
