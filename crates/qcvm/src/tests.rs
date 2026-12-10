//! Tests for the VM, using hand-assembled programs.
//!
//! With the `jit` feature, these run twice: as `tests` with the interpreter, and as `jit_tests`
//! with the JIT (see [`test_backend`]).

use std::{
    ffi::{CStr, CString},
    fmt,
    num::NonZero,
    sync::Arc,
};

use arrayvec::ArrayVec;
use strum::VariantArray;

use crate::{
    AddrDefs, Address, EmptyAddress, EntityRef, EntityTypeDef, FieldDef, FieldRef, FunctionIndex,
    GlobalDef, MAX_ARGS, MissingArguments, QcString, QcVm, ReturnValue, Type, Value, VectorField,
    VmOptions,
    load::{LoadFn, Progs, def_type, parse_arg_sizes},
    ops::Opcode,
    progs::{
        StringRef, StringTable, VmScalar, VmScalarType, VmType,
        functions::{ArgSize, FunctionBody, FunctionRegistry, Statement},
        globals::GlobalRegistry,
    },
    userdata::{
        AddrError, Context, EntityHandle, ErasedContext, ErasedFunction, FnCall, Function, QcType,
    },
};

use Opcode as O;

/// The backend that these tests run with.
fn test_backend() -> crate::Backend {
    if module_path!().ends_with("jit_tests") {
        crate::Backend::Jit
    } else {
        crate::Backend::Interpreter
    }
}

/// The options that these tests run with by default.
fn test_options() -> VmOptions {
    VmOptions {
        backend: test_backend(),
        ..VmOptions::default()
    }
}

// Program builder =================================================================================

/// Locals are allocated from here, so that globals and locals can be added in any order.
const LOCALS_START: u16 = 1000;

/// A bare-bones `progs.dat` builder, where function bodies are written as raw statements.
struct Program {
    globals: Vec<GlobalDef>,
    values: Vec<[u8; 4]>,
    next_global: u16,
    next_local: u16,
    fields: Vec<FieldDef>,
    next_field: u16,
    strings: Vec<u8>,
    functions: Vec<LoadFn>,
    statements: Vec<Statement>,
    next_builtin: i32,
}

fn stmt(opcode: Opcode, arg1: u16, arg2: u16, arg3: u16) -> Statement {
    Statement {
        opcode,
        arg1: arg1 as i16,
        arg2: arg2 as i16,
        arg3: arg3 as i16,
    }
}

/// A jump statement, which takes a relative offset rather than an address.
fn jump(opcode: Opcode, cond: u16, offset: i16) -> Statement {
    match opcode {
        O::Goto => Statement {
            opcode,
            arg1: offset,
            arg2: 0,
            arg3: 0,
        },
        _ => Statement {
            opcode,
            arg1: cond as i16,
            arg2: offset,
            arg3: 0,
        },
    }
}

fn cstring(s: &str) -> QcString {
    QcString::from_cstr(&CString::new(s).unwrap())
}

impl Program {
    fn new() -> Self {
        Self {
            globals: vec![],
            // 0..28 are the return value and parameters.
            values: vec![[0; 4]; 28],
            next_global: 28,
            next_local: LOCALS_START,
            fields: vec![],
            next_field: 0,
            // String 0 is the null string.
            strings: vec![0],
            // Function 0 is the null function, which is just `DONE`.
            functions: vec![LoadFn {
                offset: 0,
                name: cstring(""),
                source: cstring(""),
                locals: 0..0,
                args: ArrayVec::new(),
            }],
            statements: vec![stmt(O::Done, 0, 0, 0)],
            next_builtin: -1,
        }
    }

    fn set_value(&mut self, addr: u16, value: [u8; 4]) {
        let addr = addr as usize;
        if self.values.len() <= addr {
            self.values.resize(addr + 1, [0; 4]);
        }
        self.values[addr] = value;
    }

    fn global(&mut self, name: &str, ty: impl Into<VmType>, values: &[[u8; 4]]) -> u16 {
        let ty = ty.into();
        assert_eq!(values.len(), ty.num_elements());
        let addr = self.next_global;
        assert!(
            addr + (values.len() as u16) < LOCALS_START,
            "Too many globals"
        );
        self.next_global += values.len() as u16;
        self.globals.push(GlobalDef {
            save: false,
            type_: ty,
            offset: addr,
            name: cstring(name),
        });
        for (i, value) in values.iter().enumerate() {
            self.set_value(addr + i as u16, *value);
        }
        addr
    }

    /// A global without a def, as optimizing compilers emit for immediates.
    fn untyped(&mut self, value: [u8; 4]) -> u16 {
        let addr = self.next_global;
        assert!(addr + 1 < LOCALS_START, "Too many globals");
        self.next_global += 1;
        self.set_value(addr, value);
        addr
    }

    fn float(&mut self, name: &str, f: f32) -> u16 {
        self.global(name, VmScalarType::Float, &[f.to_le_bytes()])
    }

    fn vector(&mut self, name: &str, v: [f32; 3]) -> u16 {
        self.global(name, VmType::Vector, &v.map(f32::to_le_bytes))
    }

    fn string_id(&mut self, s: &str) -> i32 {
        let id = self.strings.len() as i32;
        self.strings.extend_from_slice(s.as_bytes());
        self.strings.push(0);
        id
    }

    fn string(&mut self, name: &str, s: &str) -> u16 {
        let id = self.string_id(s);
        self.string_with_id(name, id)
    }

    fn string_with_id(&mut self, name: &str, id: i32) -> u16 {
        self.global(name, VmScalarType::String, &[id.to_le_bytes()])
    }

    fn entity(&mut self, name: &str) -> u16 {
        self.global(name, VmScalarType::Entity, &[[0; 4]])
    }

    /// Defines an entity field, and a global holding a reference to it (as `qcc` does).
    fn field(&mut self, name: &str, ty: impl Into<VmType>) -> u16 {
        let ty = ty.into();
        let offset = self.next_field;
        self.next_field += ty.num_elements() as u16;
        self.fields.push(FieldDef {
            type_: ty,
            offset,
            name: cstring(name),
        });
        // `qcc` also defines the components of vector fields.
        if ty == VmType::Vector {
            for (i, component) in ["x", "y", "z"].iter().enumerate() {
                self.fields.push(FieldDef {
                    type_: VmScalarType::Float.into(),
                    offset: offset + i as u16,
                    name: cstring(&format!("{name}_{component}")),
                });
            }
        }
        self.field_ref(name, offset)
    }

    fn field_ref(&mut self, name: &str, offset: u16) -> u16 {
        self.global(
            &format!("{name}$field"),
            VmScalarType::FieldRef,
            &[i32::from(offset).to_le_bytes()],
        )
    }

    /// A global holding a pointer to function `index`.
    fn function_ptr(&mut self, index: i32) -> u16 {
        self.global(
            &format!("fn{index}"),
            VmScalarType::Function,
            &[index.to_le_bytes()],
        )
    }

    fn builtin(&mut self, name: &str, args: &[ArgSize]) -> i32 {
        let index = self.functions.len() as i32;
        self.functions.push(LoadFn {
            offset: self.next_builtin,
            name: cstring(name),
            source: cstring("<builtin>"),
            locals: 0..0,
            args: args.iter().copied().collect(),
        });
        self.next_builtin -= 1;
        index
    }

    /// A builtin with an explicit builtin number (`#number` in QuakeC), which doesn't affect the
    /// numbering of later [`Self::builtin`]s.
    fn numbered_builtin(&mut self, name: &str, number: i32) -> i32 {
        let index = self.functions.len() as i32;
        self.functions.push(LoadFn {
            offset: -number,
            name: cstring(name),
            source: cstring("<builtin>"),
            locals: 0..0,
            args: ArrayVec::new(),
        });
        index
    }

    /// Adds a function with `locals` local scalars (including its arguments, which come first).
    /// `body` is passed the address of the first local.
    fn function(
        &mut self,
        name: &str,
        args: &[ArgSize],
        locals: u16,
        body: impl FnOnce(u16) -> Vec<Statement>,
    ) -> i32 {
        let index = self.functions.len() as i32;
        let local_start = self.next_local;
        self.next_local += locals;
        let offset = self.statements.len() as i32;
        self.statements.extend(body(local_start));
        self.functions.push(LoadFn {
            offset,
            name: cstring(name),
            source: cstring("<test>"),
            locals: local_start as usize..(local_start + locals) as usize,
            args: args.iter().copied().collect(),
        });
        index
    }

    fn build(self) -> QcVm {
        self.build_with(VmOptions::default())
    }

    /// Builds the program with `options`, using the backend under test.
    fn build_with(mut self, mut options: VmOptions) -> QcVm {
        options.backend = test_backend();
        // Make sure that the locals (and the arguments of functions without locals, which come
        // after them) are inside the globals lump.
        let end = self.next_local + 3 * MAX_ARGS as u16;
        self.set_value(end, [0; 4]);

        let raw = self.values.iter().flatten().copied().collect::<Vec<u8>>();
        QcVm::from_progs(
            Progs {
                globals: GlobalRegistry::new(self.globals, &raw).unwrap(),
                entity_def: EntityTypeDef::new(self.fields),
                string_table: StringTable::new(self.strings).unwrap(),
                functions: FunctionRegistry::new(self.statements.into(), &self.functions).unwrap(),
            },
            options,
        )
    }
}

/// Reads a float global from the VM.
fn read_float(vm: &QcVm, addr: u16) -> f32 {
    match vm.global(addr).unwrap() {
        Value::Float(f) => f,
        Value::Void => 0.,
        other => panic!("Expected a float, found {other:?}"),
    }
}

fn read_vector(vm: &QcVm, addr: u16) -> [f32; 3] {
    [0, 1, 2].map(|i| read_float(vm, addr + i))
}

fn set_entity(vm: &QcVm, addr: u16, id: u64) {
    vm.set_global_scalar(addr.into(), VmScalar::Entity(NonZero::new(id)))
        .unwrap();
}

// Test host =======================================================================================

#[derive(Debug)]
struct TestError(String);

impl fmt::Display for TestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TestError {}

/// The defs of [`TestContext`]. The CRC is Quake's, as [`real_progs_vm`] loads id1's `progs.dat`.
const TEST_DEFS: AddrDefs<EmptyAddress, TestFieldAddr, EmptyAddress> =
    AddrDefs::new(Some(TEST_CRC));

/// The CRC of [`TEST_DEFS`].
const TEST_CRC: i32 = 5927;

/// Fields known to the host at compile time. Other fields go through
/// [`EntityHandle::get_dynamic`].
#[derive(VariantArray, Debug, Copy, Clone, PartialEq, Eq)]
enum TestFieldAddr {
    Float,
    Vector,
    VectorX,
    VectorY,
    VectorZ,
}

impl Address for TestFieldAddr {
    fn name(&self) -> &'static str {
        match self {
            Self::Float => "float_field",
            Self::Vector => "vector_field",
            Self::VectorX => "vector_field_x",
            Self::VectorY => "vector_field_y",
            Self::VectorZ => "vector_field_z",
        }
    }

    fn vector_field_or_scalar(&self) -> (Self, VectorField) {
        match self {
            Self::VectorX => (Self::Vector, VectorField::XOrScalar),
            Self::VectorY => (Self::Vector, VectorField::Y),
            Self::VectorZ => (Self::Vector, VectorField::Z),
            other => (*other, VectorField::XOrScalar),
        }
    }

    fn type_(&self) -> Type {
        match self {
            Self::Vector => Type::Vector,
            _ => Type::Float,
        }
    }

    fn to_u16(&self) -> u16 {
        match self {
            Self::Float => 0,
            Self::Vector | Self::VectorX => 1,
            Self::VectorY => 2,
            Self::VectorZ => 3,
        }
    }
}

type FieldMap = hashbrown::HashMap<(u64, String), Value>;

#[derive(Default)]
struct TestContext {
    /// Host fields, by entity and name.
    fields: FieldMap,
    /// Fields defined by the progs, by entity and name.
    dynamic: FieldMap,
    /// Arguments to each `OP_STATE`.
    states: Vec<(f32, Value)>,
    /// Values passed to the `record` builtin.
    recorded: Vec<Value>,
    /// How many times host fields were read and written (see [`EntityHandle::get`] and
    /// [`EntityHandle::set`]).
    host_gets: std::cell::Cell<usize>,
    host_sets: usize,
    /// The value of `float_field` of entity 1 when each `OP_STATE` ran.
    state_saw: Vec<Value>,
}

#[derive(Debug, PartialEq)]
struct TestEnt {
    id: u64,
}

impl QcType for TestEnt {
    fn type_(&self) -> Type {
        Type::Entity
    }

    fn is_null(&self) -> bool {
        self.id == 0
    }
}

fn get_field(map: &FieldMap, id: u64, name: &str, ty: Type, field: Option<VectorField>) -> Value {
    let value = map
        .get(&(id, name.to_owned()))
        .cloned()
        .unwrap_or(Value::zero(ty));
    match field {
        Some(field) => value.field(field).unwrap(),
        None => value,
    }
}

fn set_field(
    map: &mut FieldMap,
    id: u64,
    name: &str,
    ty: Type,
    field: Option<VectorField>,
    value: Value,
) {
    let existing = map.entry((id, name.to_owned())).or_insert(Value::zero(ty));
    match field {
        Some(field) => existing.set(field, value).unwrap(),
        None => *existing = value,
    }
}

impl EntityHandle for TestEnt {
    type Context = TestContext;
    type Error = TestError;

    fn get(
        &self,
        context: &TestContext,
        field: TestFieldAddr,
    ) -> Result<Value, AddrError<TestError>> {
        context.host_gets.set(context.host_gets.get() + 1);
        let (root, component) = field.vector_field_or_scalar();
        let component = (root != field).then_some(component);
        Ok(get_field(
            &context.fields,
            self.id,
            root.name(),
            root.type_(),
            component,
        ))
    }

    fn set(
        &self,
        context: &mut TestContext,
        field: TestFieldAddr,
        value: Value,
    ) -> Result<(), AddrError<TestError>> {
        context.host_sets += 1;
        let (root, component) = field.vector_field_or_scalar();
        let component = (root != field).then_some(component);
        set_field(
            &mut context.fields,
            self.id,
            root.name(),
            root.type_(),
            component,
            value,
        );
        Ok(())
    }

    fn get_dynamic(
        &self,
        context: &TestContext,
        def: &FieldDef,
        component: Option<VectorField>,
    ) -> Result<Value, AddrError<TestError>> {
        let ty = Type::try_from(def.type_).unwrap();
        Ok(get_field(
            &context.dynamic,
            self.id,
            &*def.name.to_string_lossy().unwrap_or_default(),
            ty,
            component,
        ))
    }

    fn set_dynamic(
        &self,
        context: &mut TestContext,
        def: &FieldDef,
        component: Option<VectorField>,
        value: Value,
    ) -> Result<(), AddrError<TestError>> {
        let ty = Type::try_from(def.type_).unwrap();
        set_field(
            &mut context.dynamic,
            self.id,
            &*def.name.to_string_lossy().unwrap_or_default(),
            ty,
            component,
            value,
        );
        Ok(())
    }

    fn from_erased_mut<F, O>(erased: EntityRef, callback: F) -> Result<O, TestError>
    where
        F: FnOnce(&mut Self) -> O,
    {
        Ok(callback(&mut Self {
            id: erased.map(NonZero::get).unwrap_or_default(),
        }))
    }

    fn to_erased(&self) -> EntityRef {
        NonZero::new(self.id)
    }
}

type TestFnBody = dyn Fn(&mut FnCall<'_, TestContext>, Vec<Value>) -> Value + Send + Sync;

struct TestFn {
    signature: Vec<Type>,
    body: Box<TestFnBody>,
}

impl PartialEq for TestFn {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl fmt::Debug for TestFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TestFn")
            .field("signature", &self.signature)
            .finish_non_exhaustive()
    }
}

impl QcType for TestFn {
    fn type_(&self) -> Type {
        Type::Function
    }

    fn is_null(&self) -> bool {
        false
    }
}

impl Function for TestFn {
    type Context = TestContext;
    type Error = TestError;

    fn signature(&self) -> Result<ArrayVec<Type, MAX_ARGS>, TestError> {
        Ok(self.signature.iter().copied().collect())
    }

    fn call(&self, mut context: FnCall<'_, TestContext>) -> Result<Value, TestError> {
        let args = context
            .arguments(&self.signature)
            .collect::<anyhow::Result<Vec<_>>>()
            .map_err(|e| TestError(format!("{e:#}")))?;
        Ok((self.body)(&mut context, args))
    }
}

fn builtin(
    signature: &[Type],
    body: impl Fn(&mut FnCall<'_, TestContext>, Vec<Value>) -> Value + Send + Sync + 'static,
) -> Arc<TestFn> {
    Arc::new(TestFn {
        signature: signature.to_vec(),
        body: Box::new(body),
    })
}

impl Context for TestContext {
    type Entity = TestEnt;
    type Function = TestFn;
    type Error = TestError;
    type GlobalAddr = EmptyAddress;
    type FieldAddr = TestFieldAddr;

    fn builtin(&self, def: &crate::BuiltinDef) -> Result<Arc<TestFn>, TestError> {
        Ok(
            match def
                .name
                .as_bytes()
                .ok_or(TestError(format!("Def name was null")))?
            {
                b"add" => builtin(&[Type::Float, Type::Float], |_, args| {
                    let [a, b]: [f32; 2] = args
                        .try_into()
                        .map(|args: [Value; 2]| args.map(|v| v.try_into().unwrap()))
                        .unwrap();
                    (a + b).into()
                }),
                b"record" => builtin(&[Type::AnyScalar], |ctx, mut args| {
                    ctx.recorded.push(args.remove(0));
                    Value::Void
                }),
                // Records its argument, which must be a float.
                b"record_float" => builtin(&[Type::Float], |ctx, mut args| {
                    ctx.recorded.push(args.remove(0));
                    Value::Void
                }),
                // Records its argument, which must be a string.
                b"record_string" => builtin(&[Type::String], |ctx, mut args| {
                    ctx.recorded.push(args.remove(0));
                    Value::Void
                }),
                // Records its argument, and returns it.
                b"identity" => builtin(&[Type::AnyScalar], |ctx, args| {
                    ctx.recorded.push(args[0].clone());
                    args[0].clone()
                }),
                // Calls its argument from inside a builtin, as e.g. `walkmove` runs touch functions.
                b"callback" => builtin(&[Type::Function, Type::Float], |ctx, args| {
                    let index = FunctionIndex::try_from(args[0].clone())
                        .expect("QuakeC functions should be passed as `Function::Index`");
                    ctx.call(index, (args[1].clone(),))
                        .unwrap()
                        .scalar()
                        .unwrap()
                }),
                b"hello" => builtin(&[], |_, _| Value::try_from("hello").unwrap()),
                // Records what the host has stored in `float_field` of entity 1.
                b"peek" => builtin(&[], |ctx, _| {
                    let value = get_field(&ctx.fields, 1, "float_field", Type::Float, None);
                    ctx.recorded.push(value);
                    Value::Void
                }),
                // Stores 100 in `float_field` of entity 1, from the host.
                b"poke" => builtin(&[], |ctx, _| {
                    let key = (1, "float_field".to_owned());
                    ctx.fields.insert(key, Value::Float(100.));
                    Value::Void
                }),
                // Records the builtin number it was declared with.
                name if name.starts_with(b"which") => {
                    let number = def.builtin_number().expect("builtins have numbers") as f32;
                    builtin(&[], move |ctx, _| {
                        ctx.recorded.push(number.into());
                        Value::Void
                    })
                }
                // Accepts anything, for running real `progs.dat`s.
                _ => builtin(&[], |_, _| Value::Void),
            },
        )
    }

    fn global(&self, _def: EmptyAddress) -> Result<Value, AddrError<TestError>> {
        unreachable!()
    }

    fn set_global(
        &mut self,
        _def: EmptyAddress,
        _value: Value,
    ) -> Result<(), AddrError<TestError>> {
        unreachable!()
    }

    fn state(&mut self, frame: f32, think_fn: Value) -> anyhow::Result<()> {
        let saw = get_field(&self.fields, 1, "float_field", Type::Float, None);
        self.state_saw.push(saw);
        self.states.push((frame, think_fn));
        Ok(())
    }
}

fn run<'vm>(
    vm: &'vm QcVm,
    ctx: &mut TestContext,
    function: i32,
) -> anyhow::Result<ReturnValue<'vm>> {
    vm.run(ctx, function, ())
}

/// Builds a program with a single function `main` (no arguments or locals) and runs it.
fn run_main(
    program: Program,
    body: Vec<Statement>,
    ctx: &mut TestContext,
) -> (QcVm, anyhow::Result<()>) {
    let mut program = program;
    let main = program.function("main", &[], 0, |_| body);
    let vm = program.build();
    let result = run(&vm, ctx, main).map(|_| ());
    (vm, result)
}

fn function_index(value: &Value) -> i32 {
    FunctionIndex::try_from(value.clone()).unwrap().0
}

// Tests ===========================================================================================

#[test]
fn string_table_ids_into_middle_of_strings() {
    let table = StringTable::new(b"\0hello\0world\0").unwrap();

    assert!(table.get(0).unwrap().is_null());
    assert_eq!(&table.get(1).unwrap(), c"hello");
    // `qcc` can share the suffixes of strings.
    assert_eq!(&table.get(3).unwrap(), c"llo");
    assert_eq!(&table.get(9).unwrap(), c"rld");
    // The terminator of a string is an empty, but not null, string.
    let empty = table.get(6).unwrap();
    assert!(empty.as_bytes().unwrap().is_empty());
    assert!(!empty.is_null());
    assert!(table.get(100).is_err());
    assert!(table.get(-1).is_err());

    // Unterminated lumps are terminated.
    let table = StringTable::new(b"\0abc").unwrap();
    assert_eq!(&table.get(1).unwrap(), c"abc");
    assert_eq!(&table.get(StringRef::Id(2)).unwrap(), c"bc");
}

#[test]
fn arithmetic() {
    let mut p = Program::new();
    let two = p.float("two", 2.);
    let three = p.float("three", 3.);
    let v1 = p.vector("v1", [1., 2., 3.]);
    let v2 = p.vector("v2", [4., 5., 6.]);
    let mul_f = p.float("mul_f", 0.);
    let div = p.float("div", 0.);
    let add_f = p.float("add_f", 0.);
    let sub_f = p.float("sub_f", 0.);
    let dot = p.float("dot", 0.);
    let mul_fv = p.vector("mul_fv", [0.; 3]);
    let mul_vf = p.vector("mul_vf", [0.; 3]);
    let add_v = p.vector("add_v", [0.; 3]);
    let sub_v = p.vector("sub_v", [0.; 3]);
    let copy_v = p.vector("copy_v", [0.; 3]);

    let (vm, result) = run_main(
        p,
        vec![
            stmt(O::MulF, two, three, mul_f),
            stmt(O::Div, three, two, div),
            stmt(O::AddF, two, three, add_f),
            stmt(O::SubF, two, three, sub_f),
            stmt(O::MulV, v1, v2, dot),
            stmt(O::MulFV, two, v1, mul_fv),
            stmt(O::MulVF, v1, three, mul_vf),
            stmt(O::AddV, v1, v2, add_v),
            stmt(O::SubV, v1, v2, sub_v),
            stmt(O::StoreV, v2, copy_v, 0),
            stmt(O::Done, 0, 0, 0),
        ],
        &mut TestContext::default(),
    );
    result.unwrap();

    assert_eq!(read_float(&vm, mul_f), 6.);
    assert_eq!(read_float(&vm, div), 1.5);
    assert_eq!(read_float(&vm, add_f), 5.);
    assert_eq!(read_float(&vm, sub_f), -1.);
    assert_eq!(read_float(&vm, dot), 32.);
    assert_eq!(read_vector(&vm, mul_fv), [2., 4., 6.]);
    assert_eq!(read_vector(&vm, mul_vf), [3., 6., 9.]);
    assert_eq!(read_vector(&vm, add_v), [5., 7., 9.]);
    assert_eq!(read_vector(&vm, sub_v), [-3., -3., -3.]);
    assert_eq!(read_vector(&vm, copy_v), [4., 5., 6.]);
}

#[test]
fn comparisons() {
    let mut p = Program::new();
    let one = p.float("one", 1.);
    let two = p.float("two", 2.);
    let v1 = p.vector("v1", [1., 2., 3.]);
    let v2 = p.vector("v2", [1., 2., 4.]);
    // Two different string IDs with the same contents.
    let s1 = p.string("s1", "foo");
    let s2 = p.string("s2", "foo");
    let s3 = p.string("s3", "bar");
    let e1 = p.entity("e1");
    let e2 = p.entity("e2");
    let outs = (0..20)
        .map(|i| p.float(&format!("out{i}"), -1.))
        .collect::<Vec<_>>();

    let (vm, result) = run_main(
        p,
        vec![
            stmt(O::EqF, one, one, outs[0]),
            stmt(O::NeF, one, two, outs[1]),
            stmt(O::Le, one, one, outs[2]),
            stmt(O::Ge, one, two, outs[3]),
            stmt(O::Lt, one, two, outs[4]),
            stmt(O::Gt, one, two, outs[5]),
            stmt(O::EqV, v1, v1, outs[6]),
            stmt(O::NeV, v1, v2, outs[7]),
            stmt(O::EqS, s1, s2, outs[8]),
            stmt(O::NeS, s1, s2, outs[9]),
            stmt(O::EqS, s1, s3, outs[10]),
            stmt(O::NeS, s1, s3, outs[11]),
            stmt(O::EqEnt, e1, e2, outs[12]),
            stmt(O::NeEnt, e1, e2, outs[13]),
            stmt(O::Done, 0, 0, 0),
        ],
        &mut TestContext::default(),
    );

    let _ = (e1, e2);
    result.unwrap();

    let expected = [1., 1., 1., 0., 1., 0., 1., 1., 1., 0., 0., 1., 1., 0.];
    for (i, expected) in expected.into_iter().enumerate() {
        assert_eq!(read_float(&vm, outs[i]), expected, "out{i}");
    }
}

#[test]
fn entity_comparisons() {
    let mut p = Program::new();
    let e1 = p.entity("e1");
    let e2 = p.entity("e2");
    let world = p.entity("world");
    let eq = p.float("eq", -1.);
    let ne = p.float("ne", -1.);
    let not_world = p.float("not_world", -1.);
    let not_e1 = p.float("not_e1", -1.);
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::EqEnt, e1, e2, eq),
            stmt(O::NeEnt, e1, world, ne),
            stmt(O::NotEnt, world, 0, not_world),
            stmt(O::NotEnt, e1, 0, not_e1),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();
    set_entity(&vm, e1, 5);
    set_entity(&vm, e2, 5);
    run(&vm, &mut TestContext::default(), main).unwrap();

    assert_eq!(read_float(&vm, eq), 1.);
    assert_eq!(read_float(&vm, ne), 1.);
    assert_eq!(read_float(&vm, not_world), 1.);
    assert_eq!(read_float(&vm, not_e1), 0.);
}

/// `IF`/`IFNOT` test the raw bits of their argument.
#[test]
fn truthiness() {
    let mut p = Program::new();
    let zero = p.float("zero", 0.);
    let neg_zero = p.float("neg_zero", -0.);
    let one = p.float("one", 1.);
    let null_string = p.string_with_id("null_string", 0);
    let empty_string = p.string("empty_string", "");
    let string = p.string("string", "foo");
    let null_fn = p.function_ptr(0);
    let some_fn = p.function_ptr(1);

    let conditions = [
        (zero, false),
        (neg_zero, true),
        (one, true),
        (null_string, false),
        (empty_string, true),
        (string, true),
        (null_fn, false),
        (some_fn, true),
    ];
    let if_outs = conditions
        .iter()
        .enumerate()
        .map(|(i, _)| p.float(&format!("if{i}"), -1.))
        .collect::<Vec<_>>();
    let ifnot_outs = conditions
        .iter()
        .enumerate()
        .map(|(i, _)| p.float(&format!("ifnot{i}"), -1.))
        .collect::<Vec<_>>();

    let mut body = vec![];
    for (i, (cond, _)) in conditions.iter().enumerate() {
        // out = 1; if (cond) skip; out = 0;
        body.extend([
            stmt(O::StoreF, one, if_outs[i], 0),
            jump(O::If, *cond, 2),
            stmt(O::StoreF, zero, if_outs[i], 0),
        ]);
        // out = 0; if (!cond) skip; out = 1;
        body.extend([
            stmt(O::StoreF, zero, ifnot_outs[i], 0),
            jump(O::IfNot, *cond, 2),
            stmt(O::StoreF, one, ifnot_outs[i], 0),
        ]);
    }
    body.push(stmt(O::Done, 0, 0, 0));

    let (vm, result) = run_main(p, body, &mut TestContext::default());
    result.unwrap();

    for (i, (_, expected)) in conditions.iter().enumerate() {
        let expected = if *expected { 1. } else { 0. };
        assert_eq!(read_float(&vm, if_outs[i]), expected, "IF condition {i}");
        assert_eq!(
            read_float(&vm, ifnot_outs[i]),
            expected,
            "IFNOT condition {i}"
        );
    }
}

/// `NOT_*`, `AND` and `OR` compare by value, so `-0.0` is false.
#[test]
fn logic() {
    let mut p = Program::new();
    let zero = p.float("zero", 0.);
    let neg_zero = p.float("neg_zero", -0.);
    let one = p.float("one", 1.);
    let null_string = p.string_with_id("null_string", 0);
    let empty_string = p.string("empty_string", "");
    let string = p.string("string", "foo");
    let zero_v = p.vector("zero_v", [0.; 3]);
    let some_v = p.vector("some_v", [0., 0., 1.]);
    let null_fn = p.function_ptr(0);
    let some_fn = p.function_ptr(1);
    let outs = (0..14)
        .map(|i| p.float(&format!("out{i}"), -1.))
        .collect::<Vec<_>>();

    let (vm, result) = run_main(
        p,
        vec![
            stmt(O::NotF, zero, 0, outs[0]),
            stmt(O::NotF, neg_zero, 0, outs[1]),
            stmt(O::NotF, one, 0, outs[2]),
            stmt(O::NotS, null_string, 0, outs[3]),
            // Quake treats empty strings as false here.
            stmt(O::NotS, empty_string, 0, outs[4]),
            stmt(O::NotS, string, 0, outs[5]),
            stmt(O::NotV, zero_v, 0, outs[6]),
            stmt(O::NotV, some_v, 0, outs[7]),
            stmt(O::NotFnc, null_fn, 0, outs[8]),
            stmt(O::NotFnc, some_fn, 0, outs[9]),
            stmt(O::And, one, neg_zero, outs[10]),
            stmt(O::And, one, one, outs[11]),
            stmt(O::Or, zero, neg_zero, outs[12]),
            stmt(O::Or, zero, one, outs[13]),
            stmt(O::Done, 0, 0, 0),
        ],
        &mut TestContext::default(),
    );
    result.unwrap();

    let expected = [1., 1., 0., 1., 1., 0., 1., 0., 1., 0., 0., 1., 0., 1.];
    for (i, expected) in expected.into_iter().enumerate() {
        assert_eq!(read_float(&vm, outs[i]), expected, "out{i}");
    }
}

/// Bitwise operations go through `i32`, so negative numbers work.
#[test]
fn bitwise() {
    let mut p = Program::new();
    let neg_one = p.float("neg_one", -1.);
    let five = p.float("five", 5.);
    let four = p.float("four", 4.);
    let three = p.float("three", 3.);
    let and = p.float("and", 0.);
    let or = p.float("or", 0.);
    let and2 = p.float("and2", 0.);
    let or2 = p.float("or2", 0.);

    let (vm, result) = run_main(
        p,
        vec![
            stmt(O::BitAnd, neg_one, five, and),
            stmt(O::BitOr, neg_one, five, or),
            stmt(O::BitAnd, four, three, and2),
            stmt(O::BitOr, four, three, or2),
            stmt(O::Done, 0, 0, 0),
        ],
        &mut TestContext::default(),
    );
    result.unwrap();

    assert_eq!(read_float(&vm, and), 5.);
    assert_eq!(read_float(&vm, or), -1.);
    assert_eq!(read_float(&vm, and2), 0.);
    assert_eq!(read_float(&vm, or2), 7.);
}

#[test]
fn state() {
    let mut p = Program::new();
    let frame = p.float("frame", 7.);
    let think = p.function("think", &[], 0, |_| vec![stmt(O::Done, 0, 0, 0)]);
    let think_ptr = p.function_ptr(think);

    let mut ctx = TestContext::default();
    let (_, result) = run_main(
        p,
        vec![stmt(O::State, frame, think_ptr, 0), stmt(O::Done, 0, 0, 0)],
        &mut ctx,
    );
    result.unwrap();

    assert_eq!(ctx.states.len(), 1);
    assert_eq!(ctx.states[0].0, 7.);
    assert_eq!(function_index(&ctx.states[0].1), think);
}

#[test]
fn function_pointers_are_indices() {
    let mut p = Program::new();
    // Builtins and padding make indices and statement offsets differ.
    let add = p.builtin("add", &[ArgSize::Scalar, ArgSize::Scalar]);
    let _padding = p.function("padding", &[], 0, |_| {
        vec![
            stmt(O::Done, 0, 0, 0),
            stmt(O::Done, 0, 0, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let two = p.float("two", 2.);
    let ten = p.float("ten", 10.);
    let add_ptr = p.function_ptr(add);
    let double = p.function("double", &[ArgSize::Scalar], 2, |locals| {
        let (arg, tmp) = (locals, locals + 1);
        vec![stmt(O::MulF, arg, two, tmp), stmt(O::Return, tmp, 0, 0)]
    });
    let double_ptr = p.function_ptr(double);
    let out = p.float("out", 0.);
    let fn_local = p.global("fn_local", VmScalarType::Function, &[[0; 4]]);
    let eq = p.float("eq", -1.);
    let ne = p.float("ne", -1.);

    let main = p.function("main", &[], 0, |_| {
        vec![
            // out = double(add(2, 10))
            stmt(O::StoreF, two, 4, 0),
            stmt(O::StoreF, ten, 7, 0),
            stmt(O::Call2, add_ptr, 0, 0),
            stmt(O::StoreF, 1, 4, 0),
            stmt(O::Call1, double_ptr, 0, 0),
            stmt(O::StoreF, 1, out, 0),
            // Function pointers copied around still compare equal.
            stmt(O::StoreFnc, double_ptr, fn_local, 0),
            stmt(O::EqFnc, fn_local, double_ptr, eq),
            stmt(O::NeFnc, fn_local, add_ptr, ne),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    assert_ne!(
        vm.functions().get_by_index(double).unwrap().offset,
        double,
        "The test should use a function whose index isn't its offset"
    );

    run(&vm, &mut TestContext::default(), main).unwrap();
    assert_eq!(read_float(&vm, out), 24.);
    assert_eq!(read_float(&vm, eq), 1.);
    assert_eq!(read_float(&vm, ne), 1.);

    // Functions can also be run by index or name from the host.
    let value = vm
        .run(&mut TestContext::default(), double, (4f32,))
        .unwrap();
    assert_eq!(value.float().unwrap(), 8.);
    let value = vm
        .run(&mut TestContext::default(), c"double", (5f32,))
        .unwrap();
    assert_eq!(value.get::<f32>().unwrap(), 10.);

    // The initial values of function globals are exposed as indices.
    assert_eq!(
        function_index(&vm.initial_global(double_ptr).unwrap()),
        double
    );
}

/// Functions passed through the host still compare equal to the same function in QuakeC (e.g.
/// `self.think == SUB_Null` after the host has stored `think`).
#[test]
fn function_identity_survives_the_host() {
    let mut p = Program::new();
    let identity = p.builtin("identity", &[ArgSize::Scalar]);
    let identity_ptr = p.function_ptr(identity);
    let target = p.function("target", &[], 0, |_| vec![stmt(O::Done, 0, 0, 0)]);
    let target_ptr = p.function_ptr(target);
    let stored = p.global("stored", VmScalarType::Function, &[[0; 4]]);
    let eq = p.float("eq", -1.);
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::StoreFnc, target_ptr, 4, 0),
            stmt(O::Call1, identity_ptr, 0, 0),
            stmt(O::StoreFnc, 1, stored, 0),
            stmt(O::EqFnc, stored, target_ptr, eq),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();
    assert_eq!(ctx.recorded, [FunctionIndex(target).to_value()]);
    assert_eq!(read_float(&vm, eq), 1.);
}

/// Functions provided by the host compare equal to themselves, and only to themselves.
#[test]
fn extern_function_equality() {
    let mut p = Program::new();
    let [f1, f2, f3] =
        ["f1", "f2", "f3"].map(|name| p.global(name, VmScalarType::Function, &[[0; 4]]));
    let outs = (0..4)
        .map(|i| p.float(&format!("out{i}"), -1.))
        .collect::<Vec<_>>();
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::EqFnc, f1, f2, outs[0]),
            stmt(O::NeFnc, f1, f2, outs[1]),
            stmt(O::EqFnc, f1, f3, outs[2]),
            stmt(O::NeFnc, f1, f3, outs[3]),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    let a: Arc<dyn crate::userdata::ErasedFunction> = builtin(&[], |_, _| Value::Void);
    let b: Arc<dyn crate::userdata::ErasedFunction> = builtin(&[], |_, _| Value::Void);
    assert_eq!(Value::from(a.clone()), Value::from(a.clone()));
    assert_ne!(Value::from(a.clone()), Value::from(b.clone()));

    vm.set_global(f1, a.clone().into()).unwrap();
    vm.set_global(f2, a.into()).unwrap();
    vm.set_global(f3, b.into()).unwrap();
    run(&vm, &mut TestContext::default(), main).unwrap();

    let expected = [1., 0., 0., 1.];
    for (i, expected) in expected.into_iter().enumerate() {
        assert_eq!(read_float(&vm, outs[i]), expected, "out{i}");
    }
}

#[test]
fn null_function() {
    let mut p = Program::new();
    let null_ptr = p.function_ptr(0);
    let (_, result) = run_main(
        p,
        vec![stmt(O::Call0, null_ptr, 0, 0), stmt(O::Done, 0, 0, 0)],
        &mut TestContext::default(),
    );

    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("NULL function"), "{error}");
}

/// Globals defined by the progs (rather than the host) are stored in the VM, persist between calls
/// and can be reset.
#[test]
fn mutable_mod_globals() {
    let mut p = Program::new();
    let counter = p.float("counter", 10.);
    let one = p.float("one", 1.);
    // A temporary, which has no definition.
    let temp = 900;
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::AddF, counter, one, temp),
            stmt(O::StoreF, temp, counter, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    run(&vm, &mut TestContext::default(), main).unwrap();
    run(&vm, &mut TestContext::default(), main).unwrap();
    assert_eq!(read_float(&vm, counter), 12.);
    assert_eq!(read_float(&vm, temp), 12.);
    assert_eq!(vm.initial_global(counter).unwrap(), Value::Float(10.));

    vm.reset_globals();
    assert_eq!(read_float(&vm, counter), 10.);
}

/// Storing `void` (e.g. an uninitialized temporary) is a store of zero.
#[test]
fn void_stores() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    let float_field = p.field("float_field", VmScalarType::Float);
    let _vector_field = p.field("vector_field", VmType::Vector);
    let speed = p.field("speed", VmScalarType::Float);
    let global = p.float("global", 5.);
    let void_temp = 901;
    let ptr = 902;
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::StoreF, void_temp, global, 0),
            stmt(O::Address, ent, float_field, ptr),
            stmt(O::StorePF, void_temp, ptr, 0),
            stmt(O::Address, ent, speed, ptr),
            stmt(O::StorePF, void_temp, ptr, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();
    set_entity(&vm, ent, 1);

    let mut ctx = TestContext::default();
    ctx.fields
        .insert((1, "float_field".into()), Value::Float(100.));
    ctx.dynamic.insert((1, "speed".into()), Value::Float(100.));
    run(&vm, &mut ctx, main).unwrap();

    assert_eq!(read_float(&vm, global), 0.);
    assert_eq!(ctx.fields[&(1, "float_field".into())], Value::Float(0.));
    assert_eq!(ctx.dynamic[&(1, "speed".into())], Value::Float(0.));
}

/// fteqcc's `__NULL__` is a single nameless float immediate `0`, which it uses as the null of every
/// type. In Quake that's just the zero word, so it must act as a null function/string/entity.
#[test]
fn fteqcc_null_is_null_of_every_type() {
    let mut p = Program::new();
    let null = p.float("", 0.);
    let ent = p.entity("ent");
    let world = p.entity("world");
    let touch = p.field("touch", VmScalarType::Function);
    let null_fn = p.function_ptr(0);
    let some_fn = p.function_ptr(1);
    let some_s = p.string("some_s", "hello");
    let null_s = p.string_with_id("null_s", 0);
    let fn_ne = p.float("fn_ne", -1.);
    let null_fn_ne = p.float("null_fn_ne", -1.);
    let null_fn_eq = p.float("null_fn_eq", -1.);
    let s_ne = p.float("s_ne", -1.);
    let s_eq = p.float("s_eq", -1.);
    let null_s_eq = p.float("null_s_eq", -1.);
    let world_eq = p.float("world_eq", -1.);
    let ent_eq = p.float("ent_eq", -1.);
    let ptr = 900;
    let main = p.function("main", &[], 0, |_| {
        vec![
            // self.touch = __NULL__
            stmt(O::Address, ent, touch, ptr),
            stmt(O::StorePFnc, null, ptr, 0),
            stmt(O::NeFnc, some_fn, null, fn_ne),
            stmt(O::NeFnc, null_fn, null, null_fn_ne),
            stmt(O::EqFnc, null, null_fn, null_fn_eq),
            stmt(O::NeS, some_s, null, s_ne),
            stmt(O::EqS, some_s, null, s_eq),
            stmt(O::EqS, null_s, null, null_s_eq),
            stmt(O::EqEnt, world, null, world_eq),
            stmt(O::EqEnt, ent, null, ent_eq),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();
    set_entity(&vm, ent, 1);

    let mut ctx = TestContext::default();
    ctx.dynamic
        .insert((1, "touch".into()), FunctionIndex(1).to_value());
    run(&vm, &mut ctx, main).unwrap();

    assert_eq!(
        ctx.dynamic[&(1, "touch".into())],
        Value::Function(crate::Function::NULL)
    );
    assert_eq!(read_float(&vm, fn_ne), 1.);
    assert_eq!(read_float(&vm, null_fn_ne), 0.);
    assert_eq!(read_float(&vm, null_fn_eq), 1.);
    assert_eq!(read_float(&vm, s_ne), 1.);
    assert_eq!(read_float(&vm, s_eq), 0.);
    assert_eq!(read_float(&vm, null_s_eq), 1.);
    assert_eq!(read_float(&vm, world_eq), 1.);
    assert_eq!(read_float(&vm, ent_eq), 0.);
}

/// Like Quake's `strcmp`-based `EQ_S`/`NE_S`, the null string equals `""`. Arcane Dimensions
/// checks whether a map set `targetname` with `self.targetname != ""`.
#[test]
fn null_string_equals_empty_string() {
    let mut p = Program::new();
    let null_s = p.string_with_id("null_s", 0);
    let empty_s = p.string("empty_s", "");
    let some_s = p.string("some_s", "hello");
    let null_eq_empty = p.float("null_eq_empty", -1.);
    let null_ne_empty = p.float("null_ne_empty", -1.);
    let empty_eq_null = p.float("empty_eq_null", -1.);
    let null_ne_some = p.float("null_ne_some", -1.);
    let empty_eq_some = p.float("empty_eq_some", -1.);

    let (vm, result) = run_main(
        p,
        vec![
            stmt(O::EqS, null_s, empty_s, null_eq_empty),
            stmt(O::NeS, null_s, empty_s, null_ne_empty),
            stmt(O::EqS, empty_s, null_s, empty_eq_null),
            stmt(O::NeS, null_s, some_s, null_ne_some),
            stmt(O::EqS, empty_s, some_s, empty_eq_some),
            stmt(O::Done, 0, 0, 0),
        ],
        &mut TestContext::default(),
    );
    result.unwrap();

    assert_eq!(read_float(&vm, null_eq_empty), 1.);
    assert_eq!(read_float(&vm, null_ne_empty), 0.);
    assert_eq!(read_float(&vm, empty_eq_null), 1.);
    assert_eq!(read_float(&vm, null_ne_some), 1.);
    assert_eq!(read_float(&vm, empty_eq_some), 0.);
}

/// Only the zero word is the null of every type: other mismatched values are still errors.
#[test]
fn non_null_type_mismatches_still_error() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    let touch = p.field("touch", VmScalarType::Function);
    let one = p.float("one", 1.);
    let ptr = 900;
    let body = vec![
        stmt(O::Address, ent, touch, ptr),
        stmt(O::StorePFnc, one, ptr, 0),
        stmt(O::Done, 0, 0, 0),
    ];
    let mut ctx = TestContext::default();
    let main = p.function("main", &[], 0, |_| body);
    let vm = p.build();
    set_entity(&vm, ent, 1);
    let error = format!("{:#}", run(&vm, &mut ctx, main).unwrap_err());
    assert!(error.contains("ScalarCastError"), "{error}");

    // `-0.0` isn't the zero word.
    let mut p = Program::new();
    let neg_zero = p.float("neg_zero", -0.);
    let some_fn = p.function_ptr(1);
    let out = p.float("out", -1.);
    let (_, result) = run_main(
        p,
        vec![
            stmt(O::NeFnc, some_fn, neg_zero, out),
            stmt(O::Done, 0, 0, 0),
        ],
        &mut TestContext::default(),
    );
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("ScalarCastError"), "{error}");
}

#[test]
fn null_scalar_conversions() {
    use crate::progs::{EntityField, Ptr, VmFunctionRef};

    assert!(
        StringRef::try_from(VmScalar::Entity(None))
            .unwrap()
            .is_null()
    );
    assert!(
        VmFunctionRef::try_from(VmScalar::Float(0.))
            .unwrap()
            .is_null()
    );
    assert_eq!(
        EntityRef::try_from(VmScalar::String(StringRef::default())).unwrap(),
        None
    );
    assert!(f32::try_from(VmScalar::EntityField(None, Ptr(0))).is_err());
    assert!(VmFunctionRef::try_from(VmScalar::Float(-0.)).is_err());
    assert!(StringRef::try_from(VmScalar::Float(1.)).is_err());
    // `EntityField` itself is unchanged: only a real field pointer converts.
    assert!(EntityField::try_from(VmScalar::Float(0.)).is_err());
}

#[test]
fn host_fields() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    let float_field = p.field("float_field", VmScalarType::Float);
    let vector_field = p.field("vector_field", VmType::Vector);
    let vector_field_y = p.field_ref("vector_field_y", 2);
    let value = p.float("value", 3.);
    let vector = p.vector("vector", [1., 2., 3.]);
    let loaded = p.float("loaded", 0.);
    let loaded_v = p.vector("loaded_v", [0.; 3]);
    let loaded_y = p.float("loaded_y", 0.);
    let ptr = 900;

    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::Address, ent, float_field, ptr),
            stmt(O::StorePF, value, ptr, 0),
            stmt(O::LoadF, ent, float_field, loaded),
            stmt(O::Address, ent, vector_field, ptr),
            stmt(O::StorePV, vector, ptr, 0),
            stmt(O::LoadV, ent, vector_field, loaded_v),
            stmt(O::LoadF, ent, vector_field_y, loaded_y),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();
    set_entity(&vm, ent, 3);

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();

    assert_eq!(ctx.fields[&(3, "float_field".into())], Value::Float(3.));
    assert_eq!(read_float(&vm, loaded), 3.);
    assert_eq!(read_vector(&vm, loaded_v), [1., 2., 3.]);
    assert_eq!(read_float(&vm, loaded_y), 2.);
}

/// Fields defined by the progs (e.g. `pos1` in Quake) go through `get_dynamic`/`set_dynamic`.
#[test]
fn dynamic_fields() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    // Fill in the host's fields first, so that the progs fields come after them.
    let _float_field = p.field("float_field", VmScalarType::Float);
    let _vector_field = p.field("vector_field", VmType::Vector);
    let pos1 = p.field("pos1", VmType::Vector);
    let pos1_z = p.field_ref("pos1_z", 6);
    let speed = p.field("speed", VmScalarType::Float);
    let target = p.field("target", VmScalarType::String);
    let vector = p.vector("vector", [1., 2., 3.]);
    let value = p.float("value", 9.);
    let text = p.string("text", "door");
    let ptr = 900;
    let loaded_v = p.vector("loaded_v", [0.; 3]);
    let loaded_z = p.float("loaded_z", 0.);
    let loaded_speed = p.float("loaded_speed", 0.);
    let eq = p.float("eq", 0.);

    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::Address, ent, pos1, ptr),
            stmt(O::StorePV, vector, ptr, 0),
            stmt(O::LoadV, ent, pos1, loaded_v),
            stmt(O::LoadF, ent, pos1_z, loaded_z),
            stmt(O::Address, ent, speed, ptr),
            stmt(O::StorePF, value, ptr, 0),
            stmt(O::LoadF, ent, speed, loaded_speed),
            stmt(O::Address, ent, target, ptr),
            stmt(O::StorePS, text, ptr, 0),
            stmt(O::LoadS, ent, target, 903),
            stmt(O::EqS, 903, text, eq),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();
    set_entity(&vm, ent, 2);

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();

    assert_eq!(
        ctx.dynamic[&(2, "pos1".into())],
        Value::Vector([1., 2., 3.].into())
    );
    assert_eq!(read_vector(&vm, loaded_v), [1., 2., 3.]);
    assert_eq!(read_float(&vm, loaded_z), 3.);
    assert_eq!(read_float(&vm, loaded_speed), 9.);
    assert_eq!(read_float(&vm, eq), 1.);
}

/// QuakeC can store field references and pointers into temporaries and parameters, and pass
/// fields to builtins (e.g. `find`).
#[test]
fn store_field_refs_and_pointers() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    let float_field = p.field("float_field", VmScalarType::Float);
    let record = p.builtin("record", &[ArgSize::Scalar]);
    let record_ptr = p.function_ptr(record);
    let value = p.float("value", 4.);
    let main = p.function("main", &[], 3, |locals| {
        let (field_copy, ptr) = (locals, locals + 1);
        vec![
            stmt(O::StoreFld, float_field, field_copy, 0),
            stmt(O::Address, ent, field_copy, ptr),
            stmt(O::StorePF, value, ptr, 0),
            stmt(O::StoreFld, float_field, 4, 0),
            stmt(O::Call1, record_ptr, 0, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();
    set_entity(&vm, ent, 1);

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();
    assert_eq!(ctx.fields[&(1, "float_field".into())], Value::Float(4.));
    assert_eq!(ctx.recorded, [Value::Field(FieldRef { offset: 0 })]);
}

/// Field references can go to the host and back without losing their type.
#[test]
fn field_refs_round_trip_through_the_host() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    // Fill in the host's fields first, so that `speed` comes after them.
    let _float_field = p.field("float_field", VmScalarType::Float);
    let _vector_field = p.field("vector_field", VmType::Vector);
    let speed = p.field("speed", VmScalarType::Float);
    let identity = p.builtin("identity", &[ArgSize::Scalar]);
    let identity_ptr = p.function_ptr(identity);
    let field_global = p.global("field_global", VmScalarType::FieldRef, &[[0; 4]]);
    let loaded = p.float("loaded", 0.);
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::StoreFld, speed, 4, 0),
            stmt(O::Call1, identity_ptr, 0, 0),
            stmt(O::StoreFld, 1, field_global, 0),
            stmt(O::LoadF, ent, field_global, loaded),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();
    set_entity(&vm, ent, 1);

    let mut ctx = TestContext::default();
    ctx.dynamic.insert((1, "speed".into()), Value::Float(320.));
    run(&vm, &mut ctx, main).unwrap();

    let speed_ref = Value::Field(FieldRef { offset: 4 });
    assert_eq!(ctx.recorded, std::slice::from_ref(&speed_ref));
    assert_eq!(vm.global(field_global).unwrap(), speed_ref);
    assert_eq!(read_float(&vm, loaded), 320.);
}

/// QuakeC can be re-entered from inside a builtin, and the caller carries on afterwards.
#[test]
fn nested_calls() {
    let mut p = Program::new();
    let callback = p.builtin("callback", &[ArgSize::Scalar, ArgSize::Scalar]);
    let callback_ptr = p.function_ptr(callback);
    let three = p.float("three", 3.);
    let one = p.float("one", 1.);
    let inner_result = p.float("inner_result", 0.);
    let after = p.float("after", 0.);
    let inner = p.function("inner", &[ArgSize::Scalar], 2, |locals| {
        vec![
            stmt(O::AddF, locals, one, locals + 1),
            stmt(O::Return, locals + 1, 0, 0),
        ]
    });
    let inner_ptr = p.function_ptr(inner);
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::StoreFnc, inner_ptr, 4, 0),
            stmt(O::StoreF, three, 7, 0),
            stmt(O::Call2, callback_ptr, 0, 0),
            stmt(O::StoreF, 1, inner_result, 0),
            // This must run after the nested call returns.
            stmt(O::StoreF, one, after, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    run(&vm, &mut TestContext::default(), main).unwrap();
    assert_eq!(read_float(&vm, inner_result), 4.);
    assert_eq!(read_float(&vm, after), 1.);
}

#[test]
fn runaway_loop() {
    // The JIT doesn't limit the number of statements run.
    if test_backend() == crate::Backend::Jit {
        return;
    }

    let p = Program::new();
    let (_, result) = run_main(
        p,
        vec![jump(O::Goto, 0, 1), jump(O::Goto, 0, -1)],
        &mut TestContext::default(),
    );

    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("runaway loop"), "{error}");
}

/// [`VmOptions::max_statements`] sets how many statements a call may run before it is a runaway
/// loop.
#[test]
fn max_statements_option() {
    // The JIT doesn't limit the number of statements run.
    if test_backend() == crate::Backend::Jit {
        return;
    }

    let run_with_limit = |max_statements: u32| {
        let mut p = Program::new();
        let main = p.function("main", &[], 0, |_| {
            let mut body = vec![jump(O::Goto, 0, 1); 50];
            body.push(stmt(O::Done, 0, 0, 0));
            body
        });
        let vm = p.build_with(VmOptions {
            max_statements: max_statements.try_into().unwrap(),
            ..VmOptions::default()
        });
        run(&vm, &mut TestContext::default(), main).map(|_| ())
    };

    let error = format!("{:#}", run_with_limit(10).unwrap_err());
    assert!(
        error.contains("runaway loop error: more than 10 statements"),
        "{error}"
    );
    run_with_limit(100).unwrap();
}

#[test]
fn call_depth_limit() {
    let mut p = Program::new();
    // Function pointers are indices, so we know what this one will be.
    let recurse_ptr = p.function_ptr(1);
    let recurse = p.function("recurse", &[], 0, |_| {
        vec![stmt(O::Call0, recurse_ptr, 0, 0), stmt(O::Done, 0, 0, 0)]
    });
    assert_eq!(recurse, 1);
    let vm = p.build();

    let error = format!(
        "{:#}",
        run(&vm, &mut TestContext::default(), recurse).unwrap_err()
    );
    assert!(error.contains("Call stack overflow"), "{error}");
    // Errors include the QuakeC call stack.
    assert!(error.contains("in recurse"), "{error}");
}

/// Locals start with their values from the `progs.dat`, and arguments are copied into them.
#[test]
fn locals_and_arguments() {
    let mut p = Program::new();
    let vector = p.vector("vector", [1., 2., 3.]);
    let five = p.float("five", 5.);
    let scale = p.function("scale", &[ArgSize::Vector, ArgSize::Scalar], 8, |locals| {
        let (v, f, out) = (locals, locals + 3, locals + 4);
        vec![stmt(O::MulVF, v, f, out), stmt(O::Return, out, 0, 0)]
    });
    let scale_ptr = p.function_ptr(scale);
    let out = p.vector("out", [0.; 3]);
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::StoreV, vector, 4, 0),
            stmt(O::StoreF, five, 7, 0),
            stmt(O::Call2, scale_ptr, 0, 0),
            stmt(O::StoreV, 1, out, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    run(&vm, &mut TestContext::default(), main).unwrap();
    assert_eq!(read_vector(&vm, out), [5., 10., 15.]);
}

/// Returning a scalar copies three values, the other two of which can be anything.
#[test]
fn scalar_return_values() {
    let mut p = Program::new();
    let text = p.string("text", "foo");
    let _ent = p.entity("ent");
    let get_text = p.function("get_text", &[], 0, |_| vec![stmt(O::Return, text, 0, 0)]);
    let hello = p.builtin("hello", &[]);
    let vm = p.build();

    let value = run(&vm, &mut TestContext::default(), get_text).unwrap();
    assert_eq!(&value.string().unwrap(), c"foo");
    assert_eq!(value.scalar().unwrap(), Value::try_from("foo").unwrap());
    // Builtins can be run directly too.
    let value = run(&vm, &mut TestContext::default(), hello).unwrap();
    assert_eq!(&value.string().unwrap(), c"hello");
    // Reading the return value as the wrong type is an error, but ignoring it never is.
    assert!(value.float().is_err());
    value.get::<()>().unwrap();
}

/// The caller says how to read a return value, so a float returned from a temporary is read as a
/// float even when the temporaries after it also hold floats (so all three return scalars do).
#[test]
fn float_return_values_next_to_floats() {
    let mut p = Program::new();
    let one = p.float("one", 1.);
    let two = p.float("two", 2.);
    let (tmp, next, next2) = (900, 901, 902);
    let get_float = p.function("get_float", &[], 0, |_| {
        vec![
            stmt(O::AddF, one, two, tmp),
            stmt(O::AddF, one, one, next),
            stmt(O::AddF, two, two, next2),
            stmt(O::Return, tmp, 0, 0),
        ]
    });
    let vm = p.build();

    let value = run(&vm, &mut TestContext::default(), get_float).unwrap();
    assert_eq!(value.float().unwrap(), 3.);
    assert_eq!(value.scalar().unwrap(), Value::Float(3.));
    // Read as a vector, it's the return slots as Quake would see them.
    assert_eq!(value.vector().unwrap(), glam::Vec3::new(3., 2., 4.));
}

/// Loads the real `progs.dat` from the path in `QcVM_PROGS`. If it isn't set, the test is skipped.
fn real_progs_vm() -> Option<QcVm> {
    let Some(path) = std::env::var_os("QcVM_PROGS") else {
        eprintln!("Skipping test: `QcVM_PROGS` isn't set");
        return None;
    };
    let bytes = std::fs::read(path).unwrap();
    Some(QcVm::load_with_options(std::io::Cursor::new(bytes), &TEST_DEFS, test_options()).unwrap())
}

/// Loads a real `progs.dat` (see [`real_progs_vm`]) and runs `main`.
#[test]
fn real_progs() {
    let Some(vm) = real_progs_vm() else {
        return;
    };

    let main = vm
        .functions()
        .get_by_name(&QcString::from_cstr(c"main"))
        .unwrap()
        .index;
    run(&vm, &mut TestContext::default(), main).unwrap();

    // `StartFrame` is a function global defined by `progdefs.h`.
    let start_frame = vm
        .global_defs()
        .iter()
        .find(|def| &def.name == c"StartFrame")
        .unwrap()
        .offset;
    let start_frame = function_index(&vm.initial_global(start_frame).unwrap());
    assert_eq!(
        &vm.functions().get_by_index(start_frame).unwrap().name,
        c"StartFrame"
    );
}

/// `qcc` copies arguments of any type into the parameter slots with `STORE_V`.
#[test]
fn store_v_into_parameters_is_untyped() {
    let mut p = Program::new();
    let record = p.builtin("record", &[ArgSize::Scalar]);
    let record_ptr = p.function_ptr(record);
    let text = p.string("text", "hello");
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::StoreV, text, 4, 0),
            stmt(O::Call1, record_ptr, 0, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();
    assert_eq!(ctx.recorded, [Value::try_from("hello").unwrap()]);
}

/// fteqcc copies structs three words at a time with `STORE_V`, so outside of host globals it's an
/// untyped copy that keeps the type of each word.
#[test]
fn store_v_copies_structs_untyped() {
    let mut p = Program::new();
    let text = p.string("text", "hello");
    let _func = p.function_ptr(1);
    let _num = p.float("num", 5.);
    let out = p.vector("out", [0.; 3]);
    let local = 900;
    let (vm, result) = run_main(
        p,
        vec![
            stmt(O::StoreV, text, local, 0),
            stmt(O::StoreV, local, out, 0),
            stmt(O::Done, 0, 0, 0),
        ],
        &mut TestContext::default(),
    );
    result.unwrap();
    for i in 0..3 {
        assert_eq!(vm.global(out + i).unwrap(), vm.global(text + i).unwrap());
    }
}

/// Copying non-floats with `STORE_V` is fine, but using them as a vector is still an error.
#[test]
fn store_v_copied_non_floats_are_still_typed() {
    let mut p = Program::new();
    let text = p.string("text", "hello");
    let _func = p.function_ptr(1);
    let _num = p.float("num", 5.);
    let out = p.vector("out", [0.; 3]);
    let (_, result) = run_main(
        p,
        vec![
            stmt(O::StoreV, text, 900, 0),
            stmt(O::AddV, 900, 900, out),
            stmt(O::Done, 0, 0, 0),
        ],
        &mut TestContext::default(),
    );
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("ScalarCastError"), "{error}");
}

/// `qcc` sometimes says that functions with arguments have no locals, in which case the arguments
/// are in global memory.
#[test]
fn arguments_without_locals() {
    let mut p = Program::new();
    let one = p.float("one", 1.);
    let two = p.float("two", 2.);
    let out = p.float("out", 0.);
    let add = p.function("add", &[ArgSize::Scalar, ArgSize::Scalar], 0, |locals| {
        vec![
            stmt(O::AddF, locals, locals + 1, out),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let add_ptr = p.function_ptr(add);
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::StoreF, one, 4, 0),
            stmt(O::StoreF, two, 7, 0),
            stmt(O::Call2, add_ptr, 0, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    run(&vm, &mut TestContext::default(), main).unwrap();
    assert_eq!(read_float(&vm, out), 3.);
}

/// Builds a program where `call_without_args` calls `store` (which takes an argument) without any
/// arguments, after `set_param` has left a value in the first parameter slot.
fn missing_arguments_program(options: VmOptions) -> (QcVm, [i32; 2], u16) {
    let mut p = Program::new();
    let three = p.float("three", 3.);
    let out = p.float("out", 0.);
    let store = p.function("store", &[ArgSize::Scalar], 1, |locals| {
        vec![stmt(O::StoreF, locals, out, 0), stmt(O::Done, 0, 0, 0)]
    });
    let store_ptr = p.function_ptr(store);
    let set_param = p.function("set_param", &[], 0, |_| {
        vec![stmt(O::StoreF, three, 4, 0), stmt(O::Done, 0, 0, 0)]
    });
    let call_without_args = p.function("call_without_args", &[], 0, |_| {
        vec![stmt(O::Call0, store_ptr, 0, 0), stmt(O::Done, 0, 0, 0)]
    });
    (p.build_with(options), [set_param, call_without_args], out)
}

/// By default, calling a function with fewer arguments than it takes is an error.
#[test]
fn missing_arguments_error_by_default() {
    let (vm, [set_param, call_without_args], out) = missing_arguments_program(VmOptions::default());

    run(&vm, &mut TestContext::default(), set_param).unwrap();
    let error = format!(
        "{:#}",
        run(&vm, &mut TestContext::default(), call_without_args).unwrap_err()
    );
    assert!(
        error.contains("store called with 0 args, but it takes 1"),
        "{error}"
    );
    assert_eq!(read_float(&vm, out), 0.);

    // The same goes for calls from the host.
    let store = vm
        .functions()
        .get_by_name(&QcString::from_cstr(c"store"))
        .unwrap()
        .index;
    let error = format!(
        "{:#}",
        run(&vm, &mut TestContext::default(), store).unwrap_err()
    );
    assert!(
        error.contains("store called with 0 args, but it takes 1"),
        "{error}"
    );
}

/// With [`MissingArguments::Stale`], parameter slots are global memory, so a function called with
/// fewer arguments than it takes gets the values left by the previous call.
#[test]
fn missing_arguments_use_stale_parameters_in_compat() {
    let (vm, [set_param, call_without_args], out) = missing_arguments_program(VmOptions {
        missing_arguments: MissingArguments::Stale,
        ..VmOptions::default()
    });

    run(&vm, &mut TestContext::default(), set_param).unwrap();
    run(&vm, &mut TestContext::default(), call_without_args).unwrap();
    assert_eq!(read_float(&vm, out), 3.);
}

/// Lists the calls in a real `progs.dat` (see [`real_progs_vm`]) that pass a QuakeC function fewer
/// arguments than it takes. These are bugs in the QuakeC, which only work with
/// [`MissingArguments::Stale`].
///
/// Only calls to constants (i.e. the function's own global) are checked, as other calls can't be
/// resolved statically. Builtins are variadic, so they aren't checked either.
#[test]
fn real_progs_missing_arguments() {
    let Some(vm) = real_progs_vm() else {
        return;
    };

    let functions = vm.functions();
    let mut found = vec![];
    for caller in functions.iter() {
        let crate::progs::functions::FunctionBody::Progs(body) = &caller.body else {
            continue;
        };

        for statement in body.statements.iter() {
            let Some(num_args) = (statement.opcode as usize).checked_sub(O::Call0 as usize) else {
                continue;
            };
            if num_args > O::Call8 as usize - O::Call0 as usize {
                continue;
            }

            let Ok(VmScalar::Function(crate::progs::VmFunctionRef::Ptr(ptr))) =
                vm.progs.globals.initial(statement.arg1 as u16 as usize)
            else {
                continue;
            };
            let Ok(callee) = functions.get_by_index(ptr.0) else {
                continue;
            };
            let is_constant = vm
                .global_defs()
                .iter()
                .any(|def| def.offset == statement.arg1 as u16 && def.name == callee.name);

            if is_constant && !callee.is_builtin() && num_args < callee.args.len() {
                found.push(format!(
                    "{} -> {} ({num_args} of {})",
                    caller.name,
                    callee.name,
                    callee.args.len()
                ));
            }
        }
    }

    // This is the only one in Quake's `id1/progs.dat`. If testing other progs, update this list.
    assert_eq!(found, ["ogre_smash12 -> ai_charge (0 of 1)"]);
}

/// Functions that `qcc` says have no locals (see [`QcFunctionDef::frame_range`]) still get their own
/// copy of their arguments, so a recursive call doesn't overwrite them.
#[test]
fn arguments_without_locals_are_per_frame() {
    let mut p = Program::new();
    // Function pointers are indices, so we know what this one will be.
    let rec_ptr = p.function_ptr(1);
    let one = p.float("one", 1.);
    let sum = p.float("sum", 0.);
    // void(float n) rec = { if (n) rec(n - 1); sum = sum + n; };
    let rec = p.function("rec", &[ArgSize::Scalar], 0, |n| {
        vec![
            jump(O::IfNot, n, 3),
            stmt(O::SubF, n, one, 4),
            stmt(O::Call1, rec_ptr, 0, 0),
            stmt(O::AddF, sum, n, sum),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    assert_eq!(rec, 1);
    let vm = p.build();

    vm.run(&mut TestContext::default(), rec, (2f32,)).unwrap();
    assert_eq!(read_float(&vm, sum), 3.);
}

/// Builtins are identified by number (`-first_statement`), not by their position in the function
/// table: numbers can have gaps (id1 has no `#5`), and several functions can alias one number
/// (LibreQuake's `bprint_e = #23`).
#[test]
fn builtins_are_identified_by_number() {
    let mut p = Program::new();
    let first = p.builtin("which_first", &[]);
    let bprint = p.numbered_builtin("which_bprint", 23);
    let bprint_e = p.numbered_builtin("which_bprint_e", 23);
    let spawn = p.numbered_builtin("which_spawn", 14);
    let ptrs = [first, bprint, bprint_e, spawn].map(|f| p.function_ptr(f));
    let main = p.function("main", &[], 0, |_| {
        let mut body = ptrs.map(|ptr| stmt(O::Call0, ptr, 0, 0)).to_vec();
        body.push(stmt(O::Done, 0, 0, 0));
        body
    });
    let vm = p.build();

    let numbers = [first, bprint, bprint_e, spawn]
        .map(|f| vm.functions().get_by_index(f).unwrap().builtin_number());
    assert_eq!(numbers, [Some(1), Some(23), Some(23), Some(14)]);
    assert_eq!(
        vm.functions().get_by_index(main).unwrap().builtin_number(),
        None
    );

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();
    assert_eq!(ctx.recorded, [1., 23., 23., 14.].map(Value::from).to_vec());
}

/// `fteqcc` gives builtins declared as `#0` an offset of 0. They are builtins without a number,
/// which engines look up by name.
#[test]
fn zero_offset_functions_are_unnumbered_builtins() {
    let mut p = Program::new();
    let by_name = p.numbered_builtin("by_name", 0);
    let vm = p.build();

    let def = vm.functions().get_by_index(by_name).unwrap();
    assert!(def.is_builtin());
    assert_eq!(def.builtin_number(), None);
    assert!(!vm.functions().get_by_index(0).unwrap().is_builtin());
}

/// `progs.dat`s whose CRC isn't the defs' [`QcDefs::crc`] are rejected.
#[test]
fn progs_crc_must_match_defs() {
    let header = |crc: i32| {
        let mut bytes = 6i32.to_le_bytes().to_vec();
        bytes.extend(crc.to_le_bytes());
        std::io::Cursor::new(bytes)
    };

    let err = QcVm::load(header(TEST_CRC + 1), &TEST_DEFS).unwrap_err();
    assert!(
        err.to_string()
            .contains("does not match the expected CRC 5927"),
        "{err}"
    );

    // With the right CRC, loading gets past the header (and then fails as there are no lumps).
    let err = QcVm::load(header(TEST_CRC), &TEST_DEFS).unwrap_err();
    assert!(!err.to_string().contains("CRC"), "{err}");

    // Defs without a CRC accept any CRC.
    let no_crc = AddrDefs::<EmptyAddress, TestFieldAddr, EmptyAddress>::new(None);
    let err = QcVm::load(header(TEST_CRC + 1), &no_crc).unwrap_err();
    assert!(!err.to_string().contains("CRC"), "{err}");
}

/// `fteqcc` writes 0 for the argument sizes of builtins, which Quake ignores.
#[test]
fn builtin_argument_sizes_are_ignored() {
    let mut sizes = [0; MAX_ARGS];
    let args = parse_arg_sizes(c"cvar".into(), -45, 1, &sizes).unwrap();
    assert!(args.is_empty());

    sizes[..2].copy_from_slice(&[3, 1]);
    let args = parse_arg_sizes(c"setorigin".into(), -2, 2, &sizes).unwrap();
    assert!(args.is_empty());

    // Too many arguments is still an error.
    parse_arg_sizes(c"cvar".into(), -45, MAX_ARGS as i32 + 1, &sizes).unwrap_err();
}

/// QuakeC functions' argument sizes are used to copy their arguments. Invalid sizes (e.g. the
/// zero-sized arguments in Arcane Dimensions' `progs.dat`) are treated as scalars, with a warning.
#[test]
fn quakec_argument_sizes_are_checked() {
    let mut sizes = [0; MAX_ARGS];
    sizes[..2].copy_from_slice(&[3, 1]);
    let args = parse_arg_sizes(c"f".into(), 10, 2, &sizes).unwrap();
    assert_eq!(args.as_slice(), [ArgSize::Vector, ArgSize::Scalar]);

    // Sizes past `argc` aren't read.
    sizes[2] = 0;
    parse_arg_sizes(c"f".into(), 10, 2, &sizes).unwrap();

    for invalid in [0, 2] {
        sizes[2] = invalid;
        let args = parse_arg_sizes(c"f".into(), 10, 3, &sizes).unwrap();
        assert_eq!(
            args.as_slice(),
            [ArgSize::Vector, ArgSize::Scalar, ArgSize::Scalar]
        );
    }

    // Too many arguments is still an error.
    parse_arg_sizes(c"f".into(), 10, MAX_ARGS as i32 + 1, &sizes).unwrap_err();
}

/// `fteqcc` emits definitions with types Quake doesn't know (e.g. `0xe` for the struct array
/// `intermission_levels[]` in LibreQuake), alongside definitions of their members.
#[test]
fn unknown_def_types_are_untyped() {
    assert_eq!(
        def_type("Global", c"s".into(), 0xe),
        VmScalarType::Void.into()
    );
    assert_eq!(
        def_type("Global", c"s".into(), 9),
        VmScalarType::Void.into()
    );
    assert_eq!(
        def_type("Global", c"s".into(), 8),
        VmScalarType::Void.into()
    );
    assert_eq!(
        def_type("Global", c"s".into(), 1),
        VmScalarType::String.into()
    );
    assert_eq!(def_type("Global", c"v".into(), 3), VmType::Vector);

    // The struct and its first member share an offset, in either order.
    for struct_first in [true, false] {
        let mut p = Program::new();
        let id = p.string_id("start");
        let struct_def = GlobalDef {
            save: false,
            type_: def_type("Global", c"levels".into(), 0xe),
            offset: p.next_global,
            name: cstring("levels"),
        };
        if struct_first {
            p.globals.push(struct_def.clone());
        }
        let member = p.string_with_id("levels[0].map_name", id);
        if !struct_first {
            p.globals.push(struct_def);
        }
        let vm = p.build();
        assert_eq!(
            vm.global(member).unwrap(),
            Value::try_from("start").unwrap()
        );
    }

    // The same goes for fields.
    for struct_first in [true, false] {
        let untyped = FieldDef {
            type_: def_type("Field", c"s".into(), 0xe),
            offset: 0,
            name: cstring("s"),
        };
        let float = FieldDef {
            type_: VmScalarType::Float.into(),
            offset: 0,
            name: cstring("s.f"),
        };
        let defs = if struct_first {
            [untyped, float]
        } else {
            [float, untyped]
        };
        let entity_def = EntityTypeDef::new(defs);
        assert_eq!(entity_def.get(0).unwrap().type_, VmScalarType::Float);
    }
}

// Untyped globals =================================================================================

/// Optimizing compilers strip the defs of immediates, so globals without a typed def keep their
/// raw word, which is typed when it's read.
#[test]
fn untyped_globals_are_raw_bits() {
    let def = |name: &CStr, type_: VmType, offset: u16| GlobalDef {
        save: false,
        type_,
        offset,
        name: QcString::from_cstr(name),
    };
    let raw = [
        0.5f32.to_le_bytes(),
        [0; 4],
        // Covered by a `void` def, which is untyped.
        0.25f32.to_le_bytes(),
        // Covered by a float def.
        10i32.to_le_bytes(),
        // Covered by a string def.
        1.5f32.to_le_bytes(),
    ]
    .concat();
    let globals = GlobalRegistry::new(
        [
            def(c"v", VmScalarType::Void.into(), 2),
            def(c"f", VmScalarType::Float.into(), 3),
            def(c"s", VmScalarType::String.into(), 4),
        ],
        &raw,
    )
    .unwrap();

    let initial = |i| globals.initial(i).unwrap().clone();
    assert_eq!(initial(0), VmScalar::Bits(0.5f32.to_bits()));
    assert_eq!(initial(1), VmScalar::Void);
    assert_eq!(initial(2), VmScalar::Bits(0.25f32.to_bits()));
    assert_eq!(initial(3), VmScalar::Float(f32::from_bits(10)));
    assert_eq!(
        initial(4),
        VmScalar::String(StringRef::Id(1.5f32.to_bits() as i32))
    );
}

#[test]
fn bits_convert_by_use() {
    use crate::progs::{FieldPtr, Ptr, VmFunctionRef};

    let bits = || VmScalar::Bits(10);
    assert_eq!(f32::try_from(bits()), Ok(f32::from_bits(10)));
    assert_eq!(StringRef::try_from(bits()), Ok(StringRef::Id(10)));
    assert_eq!(
        VmFunctionRef::try_from(bits()),
        Ok(VmFunctionRef::Ptr(Ptr(10)))
    );
    assert_eq!(FieldPtr::try_from(bits()), Ok(FieldPtr(Ptr(10))));
    assert!(EntityRef::try_from(bits()).is_err());

    assert!(!bits().is_null());
    assert!(!bits().is_false());
    // `-0.0` isn't null, but it is false.
    assert!(VmScalar::Bits((-0f32).to_bits()).is_false());
}

#[test]
fn untyped_float_operand() {
    let mut p = Program::new();
    let half = p.untyped(0.5f32.to_le_bytes());
    let one = p.float("one", 1.);
    let out = p.float("out", 0.);
    let (vm, result) = run_main(
        p,
        vec![stmt(O::AddF, half, one, out), stmt(O::Done, 0, 0, 0)],
        &mut TestContext::default(),
    );
    result.unwrap();
    assert_eq!(read_float(&vm, out), 1.5);
}

#[test]
fn untyped_string_operand() {
    let mut p = Program::new();
    let id = p.string_id("hello");
    let untyped = p.untyped(id.to_le_bytes());
    let typed = p.string_with_id("typed", id);
    let out = p.float("out", 0.);
    let (vm, result) = run_main(
        p,
        vec![stmt(O::EqS, untyped, typed, out), stmt(O::Done, 0, 0, 0)],
        &mut TestContext::default(),
    );
    result.unwrap();
    assert_eq!(read_float(&vm, out), 1.);
}

/// A typed global assigned from an untyped immediate (`keyType = "Key"` with the immediate's def
/// stripped) holds the raw word, which `global_as` reads with the def's type.
#[test]
fn global_as_types_copied_bits() {
    let mut p = Program::new();
    let id = p.string_id("Key");
    let immediate = p.untyped(id.to_le_bytes());
    let key_type = p.string_with_id("keyType", 0);
    let typed = p.string_with_id("typed", id);
    let (vm, result) = run_main(
        p,
        vec![
            stmt(O::StoreS, immediate, key_type, 0),
            stmt(O::Done, 0, 0, 0),
        ],
        &mut TestContext::default(),
    );
    result.unwrap();

    let Value::String(s) = vm.global_as(key_type, VmScalarType::String).unwrap() else {
        panic!("not a string");
    };
    assert_eq!(&*s.to_string_lossy().unwrap(), "Key");
    // Without a type, it falls back to a float.
    assert_eq!(
        vm.global(key_type).unwrap(),
        Value::Float(f32::from_bits(id as u32))
    );
    // Values that already have a type keep it.
    assert!(matches!(
        vm.global_as(typed, VmScalarType::Float).unwrap(),
        Value::String(_)
    ));
}

/// Untyped arguments are copied into the parameter slots as-is, and take the type of the builtin's
/// parameter. Without a type, they fall back to a float.
#[test]
fn untyped_builtin_arguments() {
    for (builtin, value, expected) in [
        ("record_string", None, Value::try_from("hello").unwrap()),
        ("record", Some(0.5f32), Value::Float(0.5)),
    ] {
        let mut p = Program::new();
        let record = p.builtin(builtin, &[ArgSize::Scalar]);
        let record_ptr = p.function_ptr(record);
        let bits = match value {
            Some(f) => f.to_le_bytes(),
            None => p.string_id("hello").to_le_bytes(),
        };
        let arg = p.untyped(bits);
        let main = p.function("main", &[], 0, |_| {
            vec![
                stmt(O::StoreF, arg, 4, 0),
                stmt(O::Call1, record_ptr, 0, 0),
                stmt(O::Done, 0, 0, 0),
            ]
        });
        let vm = p.build();

        let mut ctx = TestContext::default();
        run(&vm, &mut ctx, main).unwrap();
        assert_eq!(ctx.recorded, [expected], "{builtin}");
    }
}

#[test]
fn untyped_state_frame() {
    let mut p = Program::new();
    let frame = p.untyped(7f32.to_le_bytes());
    let think = p.function("think", &[], 0, |_| vec![stmt(O::Done, 0, 0, 0)]);
    let think_ptr = p.function_ptr(think);

    let mut ctx = TestContext::default();
    let (_, result) = run_main(
        p,
        vec![stmt(O::State, frame, think_ptr, 0), stmt(O::Done, 0, 0, 0)],
        &mut ctx,
    );
    result.unwrap();

    assert_eq!(ctx.states.len(), 1);
    assert_eq!(ctx.states[0].0, 7.);
    assert_eq!(function_index(&ctx.states[0].1), think);
}

/// A global initialized to 0 is `Void`, which is resolved to the zero of the builtin's parameter
/// type, as in Quake (e.g. `lightstyle(0, "m")` where the `0` is a shared zero global).
#[test]
fn void_builtin_argument_is_zero_of_parameter_type() {
    let mut p = Program::new();
    let record = p.builtin("record_float", &[ArgSize::Scalar]);
    let record_ptr = p.function_ptr(record);
    let zero = p.global("zero", VmScalarType::Void, &[[0; 4]]);
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::StoreF, zero, 4, 0),
            stmt(O::Call1, record_ptr, 0, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();
    assert_eq!(ctx.recorded, [Value::Float(0.)]);
}

/// Every statement operand that is read with a fixed type, and whose initial value is untyped (see
/// [`untyped_globals_are_raw_bits`]), converts to that type, and refers to a valid string or
/// function. With an optimized `progs.dat` (see [`real_progs_vm`]), there are many such globals.
#[test]
fn real_progs_untyped_globals_convert() {
    use VmScalarType as T;

    let Some(vm) = real_progs_vm() else {
        return;
    };
    let globals = &vm.progs.globals;

    let mut errors = Vec::new();
    let mut checked = std::collections::HashSet::new();
    for function in vm.functions().iter() {
        let FunctionBody::Progs(body) = &function.body else {
            continue;
        };
        for statement in body.statements.iter() {
            let (a, b) = (statement.arg1, statement.arg2);
            // Vectors are 3 floats.
            let v = |addr: i16| [(addr, T::Float), (addr + 1, T::Float), (addr + 2, T::Float)];
            let reads: Vec<(i16, T)> = match statement.opcode {
                O::MulF
                | O::Div
                | O::AddF
                | O::SubF
                | O::EqF
                | O::NeF
                | O::Le
                | O::Ge
                | O::Lt
                | O::Gt
                | O::BitAnd
                | O::BitOr => vec![(a, T::Float), (b, T::Float)],
                O::MulV | O::AddV | O::SubV | O::EqV | O::NeV => [v(a), v(b)].concat(),
                O::MulFV => [&[(a, T::Float)][..], &v(b)].concat(),
                O::MulVF => [&v(a)[..], &[(b, T::Float)]].concat(),
                O::NotF | O::StorePF => vec![(a, T::Float)],
                O::NotV | O::StorePV => v(a).into(),
                O::EqS | O::NeS => vec![(a, T::String), (b, T::String)],
                O::NotS | O::StorePS => vec![(a, T::String)],
                O::EqEnt | O::NeEnt => vec![(a, T::Entity), (b, T::Entity)],
                O::NotEnt | O::StorePEnt => vec![(a, T::Entity)],
                O::EqFnc | O::NeFnc => vec![(a, T::Function), (b, T::Function)],
                O::NotFnc | O::StorePFnc => vec![(a, T::Function)],
                O::StorePFld => vec![(a, T::FieldRef)],
                O::LoadF
                | O::LoadV
                | O::LoadS
                | O::LoadEnt
                | O::LoadFld
                | O::LoadFnc
                | O::Address => vec![(a, T::Entity), (b, T::FieldRef)],
                O::Call0
                | O::Call1
                | O::Call2
                | O::Call3
                | O::Call4
                | O::Call5
                | O::Call6
                | O::Call7
                | O::Call8 => vec![(a, T::Function)],
                O::State => vec![(a, T::Float), (b, T::Function)],
                _ => vec![],
            };

            for (addr, ty) in reads {
                let addr = addr as u16 as usize;
                let Ok(&VmScalar::Bits(bits)) = globals.initial(addr) else {
                    continue;
                };
                checked.insert(addr);
                let result = VmScalar::bits_as(ty, bits)
                    .map_err(anyhow::Error::from)
                    .and_then(|value| match value {
                        VmScalar::String(s) => vm.progs.string_table.get(s).map(drop),
                        VmScalar::Function(crate::progs::VmFunctionRef::Ptr(ptr)) => {
                            vm.functions().get_by_index(ptr.0).map(drop)
                        }
                        _ => Ok(()),
                    });
                if let Err(e) = result {
                    errors.push(format!(
                        "{}: {:?} reads global {addr} ({bits:#x}) as {ty}: {e:#}",
                        function.name, statement.opcode,
                    ));
                }
            }
        }
    }

    eprintln!("Checked {} untyped globals", checked.len());
    assert!(errors.is_empty(), "{errors:#?}");
}

/// Selecting the JIT without the `jit` feature fails to load, rather than silently interpreting.
#[cfg(not(feature = "jit"))]
#[test]
fn jit_backend_requires_the_feature() {
    let progs = include_bytes!("../benches/fixtures/bench.dat");
    let err = QcVm::load_with_options(
        std::io::Cursor::new(&progs[..]),
        &crate::BuiltinListDefs(&[]),
        VmOptions {
            backend: crate::Backend::Jit,
            ..VmOptions::default()
        },
    )
    .unwrap_err();

    assert!(err.to_string().contains("`jit` feature"), "{err:#}");
}

/// Runs `main` with `body`, which must fail, and returns the error.
fn main_error(body: impl FnOnce(&mut Program) -> Vec<Statement>) -> String {
    let mut p = Program::new();
    let body = body(&mut p);
    let (_, result) = run_main(p, body, &mut TestContext::default());
    format!("{:#}", result.expect_err("malformed progs should fail"))
}

/// A named test case: the expected error, and a function that builds the body of `main`.
type MalformedCase = (
    &'static str,
    &'static str,
    fn(&mut Program) -> Vec<Statement>,
);

/// Malformed statements are errors (never crashes) under every backend.
#[test]
fn malformed_statements() {
    let cases: [MalformedCase; _] = [
        (
            "negative operand",
            "number too small to fit in target type",
            |p| {
                let x = p.float("x", 1.);
                vec![stmt(O::AddF, 0xffff, x, x), stmt(O::Done, 0, 0, 0)]
            },
        ),
        (
            "operand past the end",
            "Global 30000 is out of range",
            |p| {
                let x = p.float("x", 1.);
                vec![stmt(O::AddF, 30000, x, x), stmt(O::Done, 0, 0, 0)]
            },
        ),
        ("store past the end", "Global 30000 is out of range", |p| {
            let x = p.float("x", 1.);
            vec![stmt(O::AddF, x, x, 30000), stmt(O::Done, 0, 0, 0)]
        }),
        (
            "jump past the end",
            "Out-of-bounds instruction access",
            |_| vec![jump(O::Goto, 0, 1000), stmt(O::Done, 0, 0, 0)],
        ),
        (
            "jump before the start",
            "Out-of-bounds instruction access",
            |_| vec![jump(O::Goto, 0, -1000), stmt(O::Done, 0, 0, 0)],
        ),
        (
            "conditional jump past the end",
            "Out-of-bounds instruction access",
            |p| {
                let x = p.float("x", 1.);
                vec![jump(O::If, x, 1000), stmt(O::Done, 0, 0, 0)]
            },
        ),
        (
            "falling off the end",
            "Out-of-bounds instruction access",
            |p| {
                let x = p.float("x", 1.);
                vec![stmt(O::AddF, x, x, x)]
            },
        ),
        (
            "zero offset goto",
            "Tried to jump with an offset of 0",
            |_| vec![jump(O::Goto, 0, 0), stmt(O::Done, 0, 0, 0)],
        ),
        ("zero offset if", "Tried to jump with an offset of 0", |p| {
            let x = p.float("x", 1.);
            vec![jump(O::If, x, 0), stmt(O::Done, 0, 0, 0)]
        }),
        ("bad function index", "NULL function (1000)", |p| {
            let f = p.function_ptr(1000);
            vec![stmt(O::Call0, f, 0, 0), stmt(O::Done, 0, 0, 0)]
        }),
        ("negative function index", "NULL function (-5)", |p| {
            let f = p.function_ptr(-5);
            vec![stmt(O::Call0, f, 0, 0), stmt(O::Done, 0, 0, 0)]
        }),
        ("nonzero arg3 to store_v", "Nonzero arg3 to STORE_V", |p| {
            let v = p.vector("v", [1., 2., 3.]);
            vec![stmt(O::StoreV, v, v, 1), stmt(O::Done, 0, 0, 0)]
        }),
        ("float operand of the wrong type", "ScalarCastError", |p| {
            let s = p.string("s", "hello");
            vec![stmt(O::AddF, s, s, s), stmt(O::Done, 0, 0, 0)]
        }),
    ];

    for (name, expected, body) in cases {
        let error = main_error(body);
        assert!(error.contains(expected), "{name}: {error}");
        assert!(error.contains("in main"), "{name}: {error}");
    }
}

/// A program whose `main` calls `bump`, which adds one (via a local) to the global `x`, which
/// starts as `initial`. Returns the program, the address of `x` and the index of `main`.
fn bump_program(initial: f32, op: Opcode) -> (Program, u16, i32) {
    let mut p = Program::new();
    let x = p.float("x", initial);
    let one = p.float("one", 1.);
    let bump_ptr = p.function_ptr(1);
    let bump = p.function("bump", &[], 1, |local| {
        vec![
            stmt(op, x, one, local),
            stmt(O::StoreF, local, x, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    assert_eq!(bump, 1);
    let main = p.function("main", &[], 0, |_| {
        vec![stmt(O::Call0, bump_ptr, 0, 0), stmt(O::Done, 0, 0, 0)]
    });
    (p, x, main)
}

/// VMs loaded from the same `progs.dat` can share compiled code, each with its own globals.
#[test]
fn compiled_code_is_shared() {
    let (p, x, main) = bump_program(1., O::AddF);
    let first = p.build();
    first.prepare().unwrap();
    let Some(code) = first.compiled() else {
        // The interpreter never compiles anything.
        assert_eq!(test_backend(), crate::Backend::Interpreter);
        return;
    };

    // Initial values aren't part of the code, so a `progs.dat` that only differs in them can
    // share it too.
    let (p, _, _) = bump_program(10., O::AddF);
    let second = p.build();
    assert!(second.prepare_with(&code).unwrap());
    // Already prepared.
    assert!(!second.prepare_with(&code).unwrap());

    run(&first, &mut TestContext::default(), main).unwrap();
    assert_eq!(read_float(&first, x), 2.);
    assert_eq!(read_float(&second, x), 10.);

    // The code outlives the VM that compiled it.
    drop((first, code));
    run(&second, &mut TestContext::default(), main).unwrap();
    run(&second, &mut TestContext::default(), main).unwrap();
    assert_eq!(read_float(&second, x), 12.);
}

/// Compiled code is only reused by VMs that it was compiled for. Others compile their own.
#[test]
fn compiled_code_requires_matching_progs() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<crate::CompiledProgs>();

    let (p, _, _) = bump_program(1., O::AddF);
    let vm = p.build();
    vm.prepare().unwrap();
    let Some(code) = vm.compiled() else {
        assert_eq!(test_backend(), crate::Backend::Interpreter);
        return;
    };

    // Different statements.
    let (p, x, main) = bump_program(1., O::SubF);
    let other = p.build();
    assert!(!other.prepare_with(&code).unwrap());
    run(&other, &mut TestContext::default(), main).unwrap();
    assert_eq!(read_float(&other, x), 0.);

    // Different options.
    let (p, _, _) = bump_program(1., O::AddF);
    let other = p.build_with(VmOptions {
        max_statements: std::num::NonZeroU32::new(1234).unwrap(),
        ..VmOptions::default()
    });
    assert!(!other.prepare_with(&code).unwrap());

    // Different host globals, including after the code was reused.
    let (p, x, _) = bump_program(1., O::AddF);
    let mut other = p.build();
    assert!(other.prepare_with(&code).unwrap());
    other.add_host_globals([x]);
    assert!(!other.prepare_with(&code).unwrap());
    let (p, x, _) = bump_program(1., O::AddF);
    let mut other = p.build();
    other.add_host_globals([x]);
    assert!(!other.prepare_with(&code).unwrap());
}

/// VMs that share compiled code can run it on several threads at once.
#[test]
fn shared_code_runs_concurrently() {
    let (p, x, main) = bump_program(0., O::AddF);
    let first = p.build();
    first.prepare().unwrap();
    let Some(code) = first.compiled() else {
        assert_eq!(test_backend(), crate::Backend::Interpreter);
        return;
    };
    let vms = std::iter::once(first)
        .chain((0..3).map(|_| {
            let vm = bump_program(0., O::AddF).0.build();
            assert!(vm.prepare_with(&code).unwrap());
            vm
        }))
        .collect::<Vec<_>>();

    std::thread::scope(|s| {
        for vm in &vms {
            s.spawn(move || {
                for _ in 0..1000 {
                    run(vm, &mut TestContext::default(), main).unwrap();
                }
            });
        }
    });
    for vm in &vms {
        assert_eq!(read_float(vm, x), 1000.);
    }
}

// Host access cache ===============================================================================

fn cached_options() -> VmOptions {
    VmOptions {
        cache_host_access: true,
        ..VmOptions::default()
    }
}

/// With [`VmOptions::cache_host_access`], stores reach the host when a builtin is called and when
/// the call returns, and loads of cached fields don't ask the host.
#[test]
fn access_cache_defers_stores_until_builtins() {
    for cache in [false, true] {
        let mut p = Program::new();
        let ent = p.entity("ent");
        let float_field = p.field("float_field", VmScalarType::Float);
        let peek = p.builtin("peek", &[]);
        let peek_ptr = p.function_ptr(peek);
        let three = p.float("three", 3.);
        let five = p.float("five", 5.);
        let loaded = p.float("loaded", 0.);
        let ptr = 900;

        let main = p.function("main", &[], 0, |_| {
            vec![
                stmt(O::Address, ent, float_field, ptr),
                stmt(O::StorePF, three, ptr, 0),
                stmt(O::LoadF, ent, float_field, loaded),
                stmt(O::Call0, peek_ptr, 0, 0),
                stmt(O::StorePF, five, ptr, 0),
                stmt(O::Done, 0, 0, 0),
            ]
        });
        let options = match cache {
            true => cached_options(),
            false => VmOptions::default(),
        };
        let vm = p.build_with(options);
        set_entity(&vm, ent, 1);

        let mut ctx = TestContext::default();
        run(&vm, &mut ctx, main).unwrap();

        assert_eq!(read_float(&vm, loaded), 3., "cache: {cache}");
        assert_eq!(ctx.recorded, [Value::Float(3.)], "cache: {cache}");
        assert_eq!(ctx.fields[&(1, "float_field".into())], Value::Float(5.));
        assert_eq!(ctx.host_sets, 2, "cache: {cache}");
        // The load after the store doesn't ask the host.
        let gets = if cache { 0 } else { 1 };
        assert_eq!(ctx.host_gets.get(), gets, "cache: {cache}");
    }
}

/// QuakeC sees what a builtin stored, rather than what it had cached before the builtin.
#[test]
fn access_cache_sees_stores_by_builtins() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    let float_field = p.field("float_field", VmScalarType::Float);
    let poke = p.builtin("poke", &[]);
    let poke_ptr = p.function_ptr(poke);
    let before = p.float("before", -1.);
    let after = p.float("after", -1.);

    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::LoadF, ent, float_field, before),
            stmt(O::Call0, poke_ptr, 0, 0),
            stmt(O::LoadF, ent, float_field, after),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build_with(cached_options());
    set_entity(&vm, ent, 1);

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();
    assert_eq!(read_float(&vm, before), 0.);
    assert_eq!(read_float(&vm, after), 100.);
}

/// A vector field and its components share cache entries, and a vector stored whole reaches the
/// host as one store.
#[test]
fn access_cache_vector_components_alias() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    let _float_field = p.field("float_field", VmScalarType::Float);
    let vector_field = p.field("vector_field", VmType::Vector);
    let vector_field_y = p.field_ref("vector_field_y", 2);
    let vector = p.vector("vector", [1., 2., 3.]);
    let seven = p.float("seven", 7.);
    let loaded_y = p.float("loaded_y", 0.);
    let loaded_v = p.vector("loaded_v", [0.; 3]);
    let ptr = 900;

    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::Address, ent, vector_field, ptr),
            stmt(O::StorePV, vector, ptr, 0),
            stmt(O::LoadF, ent, vector_field_y, loaded_y),
            stmt(O::Address, ent, vector_field_y, ptr),
            stmt(O::StorePF, seven, ptr, 0),
            stmt(O::LoadV, ent, vector_field, loaded_v),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build_with(cached_options());
    set_entity(&vm, ent, 1);

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();

    assert_eq!(read_float(&vm, loaded_y), 2.);
    assert_eq!(read_vector(&vm, loaded_v), [1., 7., 3.]);
    assert_eq!(
        ctx.fields[&(1, "vector_field".into())],
        Value::Vector([1., 7., 3.].into())
    );
    assert_eq!(ctx.host_gets.get(), 0);
    assert_eq!(ctx.host_sets, 1);
}

/// `OP_STATE` sees the stores before it.
#[test]
fn access_cache_flushes_before_state() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    let float_field = p.field("float_field", VmScalarType::Float);
    let frame = p.float("frame", 4.);
    let think = p.function("think", &[], 0, |_| vec![stmt(O::Done, 0, 0, 0)]);
    let think_ptr = p.function_ptr(think);
    let ptr = 900;

    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::Address, ent, float_field, ptr),
            stmt(O::StorePF, frame, ptr, 0),
            stmt(O::State, frame, think_ptr, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build_with(cached_options());
    set_entity(&vm, ent, 1);

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();
    assert_eq!(ctx.state_saw, [Value::Float(4.)]);
}

/// Stores made before an error still reach the host.
#[test]
fn access_cache_flushes_on_error() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    let float_field = p.field("float_field", VmScalarType::Float);
    let null_ptr = p.function_ptr(0);
    let six = p.float("six", 6.);
    let ptr = 900;

    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::Address, ent, float_field, ptr),
            stmt(O::StorePF, six, ptr, 0),
            stmt(O::Call0, null_ptr, 0, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build_with(cached_options());
    set_entity(&vm, ent, 1);

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap_err();
    assert_eq!(ctx.fields[&(1, "float_field".into())], Value::Float(6.));
}

/// QuakeC called from a builtin sees the stores made before the builtin, and the caller sees the
/// stores made by it.
#[test]
fn access_cache_nested_calls() {
    let mut p = Program::new();
    let ent = p.entity("ent");
    let float_field = p.field("float_field", VmScalarType::Float);
    let callback = p.builtin("callback", &[ArgSize::Scalar, ArgSize::Scalar]);
    let callback_ptr = p.function_ptr(callback);
    let record = p.builtin("record", &[ArgSize::Scalar]);
    let record_ptr = p.function_ptr(record);
    let two = p.float("two", 2.);
    let loaded = p.float("loaded", 0.);
    let ptr = 900;

    // Records `float_field`, then doubles it.
    let inner = p.function("inner", &[ArgSize::Scalar], 2, |locals| {
        let tmp = locals + 1;
        vec![
            stmt(O::LoadF, ent, float_field, tmp),
            stmt(O::StoreF, tmp, 4, 0),
            stmt(O::Call1, record_ptr, 0, 0),
            stmt(O::LoadF, ent, float_field, tmp),
            stmt(O::MulF, tmp, two, tmp),
            stmt(O::Address, ent, float_field, ptr),
            stmt(O::StorePF, tmp, ptr, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let inner_ptr = p.function_ptr(inner);

    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::Address, ent, float_field, ptr),
            stmt(O::StorePF, two, ptr, 0),
            stmt(O::StoreFnc, inner_ptr, 4, 0),
            stmt(O::StoreF, two, 7, 0),
            stmt(O::Call2, callback_ptr, 0, 0),
            stmt(O::LoadF, ent, float_field, loaded),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build_with(cached_options());
    set_entity(&vm, ent, 1);

    let mut ctx = TestContext::default();
    run(&vm, &mut ctx, main).unwrap();
    assert_eq!(ctx.recorded, [Value::Float(2.)]);
    assert_eq!(read_float(&vm, loaded), 4.);
    assert_eq!(ctx.fields[&(1, "float_field".into())], Value::Float(4.));
}

// Erased builtins =================================================================================

type ErasedBody = dyn Fn(FnCall<'_>) -> anyhow::Result<Value> + Send + Sync;

/// A builtin implementing [`ErasedFunction`] directly, so that it can opt out of the host's
/// context with [`ErasedFunction::dyn_needs_host`].
struct ErasedTestFn {
    signature: Vec<Type>,
    needs_host: bool,
    body: Box<ErasedBody>,
}

impl PartialEq for ErasedTestFn {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl fmt::Debug for ErasedTestFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ErasedTestFn")
            .field("signature", &self.signature)
            .finish_non_exhaustive()
    }
}

impl QcType for ErasedTestFn {
    fn type_(&self) -> Type {
        Type::Function
    }

    fn is_null(&self) -> bool {
        false
    }
}

impl ErasedFunction for ErasedTestFn {
    fn dyn_signature(&self) -> anyhow::Result<ArrayVec<Type, MAX_ARGS>> {
        Ok(self.signature.iter().copied().collect())
    }

    fn dyn_needs_host(&self) -> bool {
        self.needs_host
    }

    fn dyn_call(&self, context: FnCall<'_>) -> anyhow::Result<Value> {
        (self.body)(context)
    }
}

fn erased_builtin(
    signature: &[Type],
    needs_host: bool,
    body: impl Fn(FnCall<'_>) -> anyhow::Result<Value> + Send + Sync + 'static,
) -> Arc<dyn ErasedFunction> {
    Arc::new(ErasedTestFn {
        signature: signature.to_vec(),
        needs_host,
        body: Box::new(body),
    })
}

/// A host that resolves builtins to [`ErasedTestFn`]s by name, counting resolutions, and keeps
/// its fields in a [`TestContext`].
#[derive(Default)]
struct ErasedTestContext {
    inner: TestContext,
    builtins: Vec<(&'static str, Arc<dyn ErasedFunction>)>,
    resolutions: std::cell::Cell<usize>,
    recorded: Vec<Value>,
}

impl ErasedTestContext {
    fn with(builtins: Vec<(&'static str, Arc<dyn ErasedFunction>)>) -> Self {
        Self {
            builtins,
            ..Self::default()
        }
    }

    /// The host's own context, from a builtin's.
    fn of<'a>(call: &'a mut FnCall<'_>) -> &'a mut Self {
        call.context_mut()
            .dyn_as_any_mut()
            .and_then(|context| context.downcast_mut())
            .expect("builtins that need the host get its own context")
    }
}

impl ErasedContext for ErasedTestContext {
    fn dyn_as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn dyn_builtin(&self, def: &crate::BuiltinDef) -> anyhow::Result<Arc<dyn ErasedFunction>> {
        self.resolutions.set(self.resolutions.get() + 1);
        let name = def.name.as_bytes().unwrap_or_default();
        self.builtins
            .iter()
            .find(|(n, _)| n.as_bytes() == name)
            .map(|(_, f)| f.clone())
            .ok_or_else(|| anyhow::format_err!("no builtin {:?}", def.name))
    }

    fn dyn_entity_get(
        &self,
        erased_ent: EntityRef,
        field: u16,
        ty: Type,
        entity_def: &EntityTypeDef,
    ) -> anyhow::Result<Value, AddrError<anyhow::Error>> {
        self.inner.dyn_entity_get(erased_ent, field, ty, entity_def)
    }

    fn dyn_entity_set(
        &mut self,
        erased_ent: EntityRef,
        field: u16,
        value: Value,
        entity_def: &EntityTypeDef,
    ) -> anyhow::Result<(), AddrError<anyhow::Error>> {
        self.inner.dyn_entity_set(erased_ent, field, value, entity_def)
    }

    fn dyn_global(&self, def: u16, ty: Type) -> Result<Value, AddrError<anyhow::Error>> {
        self.inner.dyn_global(def, ty)
    }

    fn dyn_set_global(&mut self, def: u16, value: Value) -> Result<(), AddrError<anyhow::Error>> {
        self.inner.dyn_set_global(def, value)
    }

    fn dyn_global_type(&self, def: u16) -> Option<Type> {
        self.inner.dyn_global_type(def)
    }
}

/// A builtin that does nothing, without the host.
fn nop() -> Arc<dyn ErasedFunction> {
    erased_builtin(&[], false, |_| Ok(Value::Void))
}

/// With [`VmOptions::cache_builtins`], each builtin is resolved on its first call only, and
/// reloading the program resolves it again.
#[test]
fn cache_builtins_resolves_once_per_load() {
    for cache in [false, true] {
        let build = || {
            let mut p = Program::new();
            let nop = p.builtin("nop", &[]);
            let nop_ptr = p.function_ptr(nop);
            let main = p.function("main", &[], 0, |_| {
                vec![
                    stmt(O::Call0, nop_ptr, 0, 0),
                    stmt(O::Call0, nop_ptr, 0, 0),
                    stmt(O::Call0, nop_ptr, 0, 0),
                    stmt(O::Done, 0, 0, 0),
                ]
            });
            let vm = p.build_with(VmOptions {
                cache_builtins: cache,
                ..VmOptions::default()
            });
            (vm, main)
        };

        let mut ctx = ErasedTestContext::with(vec![("nop", nop())]);
        let (vm, main) = build();
        vm.run(&mut ctx, main, ()).unwrap();
        vm.run(&mut ctx, main, ()).unwrap();
        let expected = if cache { 1 } else { 6 };
        assert_eq!(ctx.resolutions.get(), expected, "cache: {cache}");

        // A new load of the same program resolves builtins again.
        let (vm, main) = build();
        vm.run(&mut ctx, main, ()).unwrap();
        let expected = if cache { 2 } else { 9 };
        assert_eq!(ctx.resolutions.get(), expected, "cache: {cache}");
    }
}

/// [`crate::userdata::BuiltinArgs`] reads arguments as the builtin's types, borrowing strings
/// from the string lump (including suffixes of strings) and from the host.
#[test]
fn builtin_args_are_typed_and_borrowed() {
    let probe = erased_builtin(
        &[Type::String, Type::String, Type::Float, Type::Vector, Type::String],
        true,
        |call| {
            let (args, mut call) = call.split();
            let literal = args.string_bytes(0)?;
            let suffix = args.string_bytes(1)?;
            let float = args.float(2)?;
            let vector = args.vector(3)?;
            let null = args.string_bytes(4)?;
            // Not passed.
            let missing = args.float(7)?;

            // The borrowed strings can be held while the context is used.
            let ctx = ErasedTestContext::of(&mut call);
            ctx.recorded.extend([
                Value::String(literal.map(QcString::from_bytes_without_nul).unwrap_or_default()),
                Value::String(suffix.map(QcString::from_bytes_without_nul).unwrap_or_default()),
                Value::Float(float),
                Value::Vector(vector),
                Value::Float(null.is_none() as u8 as f32),
                Value::Float(missing),
                Value::Float(args.len() as f32),
                Value::String(args.string(1)?),
            ]);
            Ok(Value::Void)
        },
    );

    let mut p = Program::new();
    let probe_index = p.builtin("probe", &[]);
    let probe_ptr = p.function_ptr(probe_index);
    let hello_id = p.string_id("hello");
    let hello = p.string_with_id("hello", hello_id);
    let llo = p.string_with_id("llo", hello_id + 2);
    let half = p.float("half", 0.5);
    let vector = p.vector("vector", [1., 2., 3.]);
    let null = p.string_with_id("null", 0);
    let main = p.function("main", &[], 0, |_| {
        vec![
            stmt(O::StoreS, hello, 4, 0),
            stmt(O::StoreS, llo, 7, 0),
            stmt(O::StoreF, half, 10, 0),
            stmt(O::StoreV, vector, 13, 0),
            stmt(O::StoreS, null, 16, 0),
            stmt(O::Call5, probe_ptr, 0, 0),
            stmt(O::Done, 0, 0, 0),
        ]
    });
    let vm = p.build();

    let mut ctx = ErasedTestContext::with(vec![("probe", probe.clone())]);
    vm.run(&mut ctx, main, ()).unwrap();
    assert_eq!(
        ctx.recorded,
        [
            Value::String(cstring("hello")),
            Value::String(cstring("llo")),
            Value::Float(0.5),
            Value::Vector([1., 2., 3.].into()),
            Value::Float(1.),
            Value::Float(0.),
            Value::Float(5.),
            Value::String(cstring("llo")),
        ]
    );

    // Strings from the host are borrowed from the host's string.
    ctx.recorded.clear();
    vm.run_dynamic(
        &mut ctx,
        &*probe,
        (
            QcString::from("from host"),
            QcString::from("too"),
            2.,
            glam::Vec3::X,
            QcString::NULL,
        ),
    )
    .unwrap();
    assert_eq!(ctx.recorded[0], Value::String(cstring("from host")));
    assert_eq!(ctx.recorded[1], Value::String(cstring("too")));
    assert_eq!(ctx.recorded[4], Value::Float(1.));
}

/// With [`VmOptions::cache_host_access`], a builtin that doesn't need the host doesn't flush the
/// cache, so QuakeC's loads after it are still served from the cache. One that needs the host
/// sees every store before it.
#[test]
fn builtins_without_the_host_keep_the_access_cache() {
    for needs_host in [false, true] {
        let peek = erased_builtin(&[], needs_host, |mut call| {
            if call_needs_host(&mut call) {
                let ctx = ErasedTestContext::of(&mut call);
                let value = get_field(&ctx.inner.fields, 1, "float_field", Type::Float, None);
                ctx.recorded.push(value);
            }
            Ok(Value::Void)
        });

        let mut p = Program::new();
        let ent = p.entity("ent");
        let float_field = p.field("float_field", VmScalarType::Float);
        let peek_index = p.builtin("peek", &[]);
        let peek_ptr = p.function_ptr(peek_index);
        let three = p.float("three", 3.);
        let loaded = p.float("loaded", 0.);
        let ptr = 900;
        let main = p.function("main", &[], 0, |_| {
            vec![
                stmt(O::Address, ent, float_field, ptr),
                stmt(O::StorePF, three, ptr, 0),
                stmt(O::Call0, peek_ptr, 0, 0),
                stmt(O::LoadF, ent, float_field, loaded),
                stmt(O::Done, 0, 0, 0),
            ]
        });
        let vm = p.build_with(cached_options());
        set_entity(&vm, ent, 1);

        let mut ctx = ErasedTestContext::with(vec![("peek", peek)]);
        vm.run(&mut ctx, main, ()).unwrap();

        assert_eq!(read_float(&vm, loaded), 3., "needs host: {needs_host}");
        // Either way, the store reaches the host exactly once.
        assert_eq!(ctx.inner.host_sets, 1, "needs host: {needs_host}");
        assert_eq!(
            ctx.inner.fields[&(1, "float_field".into())],
            Value::Float(3.)
        );
        if needs_host {
            // The builtin saw the store, and cleared the cache, so the load asked the host.
            assert_eq!(ctx.recorded, [Value::Float(3.)]);
            assert_eq!(ctx.inner.host_gets.get(), 1);
        } else {
            assert_eq!(ctx.inner.host_gets.get(), 0);
        }
    }
}

/// Whether the builtin was given the host's own context.
fn call_needs_host(call: &mut FnCall<'_>) -> bool {
    call.context_mut()
        .dyn_as_any_mut()
        .is_some_and(|context| context.is::<ErasedTestContext>())
}

/// A context that borrows its state rather than owning it, which it can't be downcast to.
struct BorrowingContext<'a> {
    inner: &'a mut TestContext,
    builtin: Arc<dyn ErasedFunction>,
    calls: &'a mut usize,
}

impl ErasedContext for BorrowingContext<'_> {
    fn dyn_builtin(&self, _def: &crate::BuiltinDef) -> anyhow::Result<Arc<dyn ErasedFunction>> {
        Ok(self.builtin.clone())
    }

    /// Runs its own builtins with its own type, which `dyn_call` couldn't.
    fn dyn_call_builtin(
        &mut self,
        function: &dyn ErasedFunction,
        args: crate::userdata::BuiltinArgs<'_>,
    ) -> Option<anyhow::Result<Value>> {
        (function as &dyn std::any::Any).downcast_ref::<ErasedTestFn>()?;
        *self.calls += 1;
        Some(Ok(Value::Float(args.len() as f32 + *self.calls as f32)))
    }

    fn dyn_entity_get(
        &self,
        erased_ent: EntityRef,
        field: u16,
        ty: Type,
        entity_def: &EntityTypeDef,
    ) -> anyhow::Result<Value, AddrError<anyhow::Error>> {
        self.inner.dyn_entity_get(erased_ent, field, ty, entity_def)
    }

    fn dyn_entity_set(
        &mut self,
        erased_ent: EntityRef,
        field: u16,
        value: Value,
        entity_def: &EntityTypeDef,
    ) -> anyhow::Result<(), AddrError<anyhow::Error>> {
        self.inner.dyn_entity_set(erased_ent, field, value, entity_def)
    }

    fn dyn_global(&self, def: u16, ty: Type) -> Result<Value, AddrError<anyhow::Error>> {
        self.inner.dyn_global(def, ty)
    }

    fn dyn_set_global(&mut self, def: u16, value: Value) -> Result<(), AddrError<anyhow::Error>> {
        self.inner.dyn_set_global(def, value)
    }

    fn dyn_global_type(&self, def: u16) -> Option<Type> {
        self.inner.dyn_global_type(def)
    }
}

/// A context that isn't `'static` calls its builtins itself (see
/// [`ErasedContext::dyn_call_builtin`]), with or without the access cache in front of it.
#[test]
fn borrowing_contexts_call_their_own_builtins() {
    for cache_host_access in [false, true] {
        let mut p = Program::new();
        let host = p.builtin("host", &[]);
        let host_ptr = p.function_ptr(host);
        let main = p.function("main", &[], 0, |_| {
            vec![
                stmt(O::Call0, host_ptr, 0, 0),
                stmt(O::Call0, host_ptr, 0, 0),
                // The return value of the last call.
                stmt(O::Return, 1, 0, 0),
            ]
        });
        let vm = p.build_with(VmOptions {
            cache_host_access,
            ..VmOptions::default()
        });

        let mut inner = TestContext::default();
        let mut calls = 0;
        let mut ctx = BorrowingContext {
            inner: &mut inner,
            builtin: erased_builtin(&[], true, |_| anyhow::bail!("called with `dyn_call`")),
            calls: &mut calls,
        };
        let result = vm.run(&mut ctx, main, ()).unwrap();
        assert_eq!(result.float().unwrap(), 2.);
        assert_eq!(calls, 2, "cache_host_access: {cache_host_access}");
    }
}
