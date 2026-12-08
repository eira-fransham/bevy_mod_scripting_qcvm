//! Benchmarks of the VM with a minimal host, so that the VM's own overhead dominates.
//!
//! Uses `fixtures/bench.qc`, compiled with `fteqcc -O0`.

use std::{hint::black_box, num::NonZeroU64, sync::Arc};

use criterion::{Criterion, criterion_group, criterion_main};
use qcvm::{
    Backend, BuiltinDef, BuiltinListDefs, EntityRef, EntityTypeDef, MAX_ARGS, QcString, QcVm, Type,
    Value, VmOptions,
    arrayvec::ArrayVec,
    userdata::{AddrError, ErasedContext, ErasedFunction, FnCall, QcType},
};

const PROGS: &[u8] = include_bytes!("fixtures/bench.dat");

/// `fabs` (#1).
#[derive(Debug, PartialEq)]
struct Fabs;

impl QcType for Fabs {
    fn type_(&self) -> Type {
        Type::Function
    }
    fn is_null(&self) -> bool {
        false
    }
}

impl ErasedFunction for Fabs {
    fn dyn_signature(&self) -> anyhow::Result<ArrayVec<Type, MAX_ARGS>> {
        Ok([Type::Float].into_iter().collect())
    }

    fn dyn_call(&self, context: FnCall<'_>) -> anyhow::Result<Value> {
        let arg = context.arguments(&[Type::Float]).next().unwrap()?;
        Ok(Value::Float(f32::try_from(arg)?.abs()))
    }
}

/// A host with `self` and `time` as host globals, and entities stored densely by field offset.
struct Host {
    self_addr: u16,
    time_addr: u16,
    self_: EntityRef,
    time: f32,
    /// Entity `n` has handle `n + 1`.
    entities: Vec<Vec<Value>>,
    fabs: Arc<dyn ErasedFunction>,
}

impl Host {
    fn new(vm: &QcVm) -> Self {
        let addr = |name: &str| {
            vm.global_defs()
                .iter()
                .find(|def| def.name.as_bytes() == Some(name.as_bytes()))
                .unwrap_or_else(|| panic!("No global {name}"))
                .offset
        };
        let num_fields = vm
            .field_defs()
            .iter()
            .map(|def| def.offset as usize + 3)
            .max()
            .unwrap_or_default();
        let field = |name: &str| {
            vm.field_defs()
                .iter()
                .find(|def| def.name.as_bytes() == Some(name.as_bytes()))
                .unwrap_or_else(|| panic!("No field {name}"))
                .offset as usize
        };

        let mut entity = vec![Value::Void; num_fields];
        entity[field("health")] = Value::Float(100.);
        entity[field("classname")] = Value::String(QcString::from_str("player"));
        for (i, v) in [1., 2., 3.].into_iter().enumerate() {
            entity[field("velocity") + i] = Value::Float(v);
        }

        Self {
            self_addr: addr("self"),
            time_addr: addr("time"),
            self_: NonZeroU64::new(1),
            time: 1.,
            entities: vec![entity],
            fabs: Arc::new(Fabs),
        }
    }

    fn entity(&self, ent: EntityRef) -> Result<&Vec<Value>, AddrError<anyhow::Error>> {
        let ent = ent.ok_or_else(|| anyhow::format_err!("world"))?;
        Ok(&self.entities[ent.get() as usize - 1])
    }
}

impl ErasedContext for Host {
    fn dyn_builtin(&self, def: &BuiltinDef) -> anyhow::Result<Arc<dyn ErasedFunction>> {
        match def.builtin_number() {
            Some(1) => Ok(self.fabs.clone()),
            _ => anyhow::bail!("No builtin {}", def.name),
        }
    }

    fn dyn_entity_get(
        &self,
        ent: EntityRef,
        field: u16,
        ty: Type,
        _: &EntityTypeDef,
    ) -> Result<Value, AddrError<anyhow::Error>> {
        let fields = self.entity(ent)?;
        let field = field as usize;
        let scalar = |i: usize| -> Result<f32, AddrError<anyhow::Error>> {
            Ok(fields[i].clone().or_zero(Type::Float).try_into()?)
        };
        Ok(match ty {
            Type::Vector => {
                Value::Vector([scalar(field)?, scalar(field + 1)?, scalar(field + 2)?].into())
            }
            _ => fields[field].clone(),
        })
    }

    fn dyn_entity_set(
        &mut self,
        ent: EntityRef,
        field: u16,
        value: Value,
        _: &EntityTypeDef,
    ) -> Result<(), AddrError<anyhow::Error>> {
        let ent = ent.ok_or_else(|| anyhow::format_err!("world"))?;
        let fields = &mut self.entities[ent.get() as usize - 1];
        let field = field as usize;
        match value {
            Value::Vector(v) => {
                for (i, c) in v.to_array().into_iter().enumerate() {
                    fields[field + i] = Value::Float(c);
                }
            }
            value => fields[field] = value,
        }
        Ok(())
    }

    fn dyn_global(&self, def: u16, ty: Type) -> Result<Value, AddrError<anyhow::Error>> {
        match (def, ty) {
            (_, Type::Vector) => Err(AddrError::OutOfRange),
            (d, _) if d == self.self_addr => Ok(Value::Entity(self.self_)),
            (d, _) if d == self.time_addr => Ok(Value::Float(self.time)),
            _ => Err(AddrError::OutOfRange),
        }
    }

    fn dyn_set_global(&mut self, def: u16, value: Value) -> Result<(), AddrError<anyhow::Error>> {
        match value {
            Value::Entity(e) if def == self.self_addr => self.self_ = e,
            Value::Float(f) if def == self.time_addr => self.time = f,
            _ => return Err(AddrError::OutOfRange),
        }
        Ok(())
    }

    fn dyn_global_type(&self, def: u16) -> Option<Type> {
        if def == self.self_addr {
            Some(Type::Entity)
        } else if def == self.time_addr {
            Some(Type::Float)
        } else {
            None
        }
    }
}

fn load(backend: Backend) -> QcVm {
    // Defs that know nothing (and accept any CRC), so that every global is either the VM's or the
    // host's (see [`Host`]).
    QcVm::load_with_options(
        std::io::Cursor::new(PROGS),
        &BuiltinListDefs(&[]),
        VmOptions {
            backend,
            ..VmOptions::default()
        },
    )
    .unwrap()
}

/// The backends to benchmark: the JIT too, if it's enabled.
fn backends() -> Vec<(&'static str, Backend)> {
    let mut backends = vec![("interpreter", Backend::Interpreter)];
    if cfg!(feature = "jit") {
        backends.push(("jit", Backend::Jit));
    }
    backends
}

fn benches(c: &mut Criterion) {
    for (name, backend) in backends() {
        let mut vm = load(backend);
        let host = Host::new(&vm);
        vm.add_host_globals([host.self_addr, host.time_addr]);
        vm.prepare().unwrap();
        let vm = vm;
        let mut host = host;

        let think = QcString::from_str("bench_think");
        c.bench_function(&format!("{name}/think"), |b| {
            b.iter(|| {
                vm.run(&mut host, think.clone(), ())
                    .unwrap()
                    .get::<()>()
                    .unwrap()
            })
        });

        let fib = QcString::from_str("fib");
        c.bench_function(&format!("{name}/fib(15)"), |b| {
            b.iter(|| {
                vm.run(&mut host, fib.clone(), (black_box(15.),))
                    .unwrap()
                    .float()
                    .unwrap()
            })
        });

        // Seismon runs ~72 callbacks a frame, so per-run overhead matters.
        let tiny = vm
            .functions()
            .get_by_name(&QcString::from_str("tiny"))
            .unwrap()
            .index;
        c.bench_function(&format!("{name}/72 tiny runs"), |b| {
            b.iter(|| {
                for _ in 0..72 {
                    black_box(vm.run(&mut host, tiny, ()).unwrap().float().unwrap());
                }
            })
        });
    }
}

criterion_group!(vm_benches, benches);
criterion_main!(vm_benches);
