//! Lowers QuakeC functions to Cranelift IR.
//!
//! Each statement is lowered to the same steps as the interpreter takes for it, in the same order,
//! so that side effects (e.g. reading globals that the host provides) and errors match. Values are
//! kept in memory (the frame, the globals and the last return value) between statements, and only
//! fast paths are inlined: anything else calls a helper in [`runtime`](super::runtime).
//!
//! A [`Slot`] in memory is loaded as an [`SlotVal`]: its tag, aux and payload words.

use std::ops::Range;

use cranelift_codegen::ir::{
    self, AbiParam, BlockArg, InstBuilder as _, MemFlagsData, StackSlotData, StackSlotKind,
    condcodes::{FloatCC, IntCC},
    types::{F32, I8, I32, I64},
};
use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};
use cranelift_frontend::FunctionBuilder;

use super::{
    abi::tag,
    cfg::{Cfg, Exit, Target},
    inputs::CodeInputs,
    resolve::{Access, GlobalLayout as _, Loc, Mem, resolve, resolve_index},
    runtime::{self, fail, truth},
};
use crate::{
    ops::Opcode,
    progs::functions::{QcFunctionRef, Statement},
};

/// The size of a [`Slot`](super::abi::Slot) in memory.
const SLOT: i32 = 16;
/// The offsets of a slot's fields.
const TAG: i32 = 0;
const AUX: i32 = 4;
const BITS: i32 = 8;

/// The parameter slots, see `ops::PARAMETER_SLOTS`.
const PARAMETER_SLOTS: Range<i16> =
    crate::FIRST_ARG_ADDR as i16..(crate::FIRST_ARG_ADDR as usize + crate::MAX_ARGS * 3) as i16;

/// The signature of compiled QuakeC functions, see [`runtime::NativeFn`].
pub(crate) fn signature(call_conv: CallConv) -> ir::Signature {
    let mut sig = ir::Signature::new(call_conv);
    sig.params.extend([AbiParam::new(I64); 3]);
    sig.returns.push(AbiParam::new(I32));
    sig
}

/// A slot loaded into registers.
#[derive(Clone, Copy)]
struct SlotVal {
    tag: ir::Value,
    aux: ir::Value,
    bits: ir::Value,
}

/// Blocks that are emitted after the function body, as the builder can't switch away from a
/// block before it's terminated.
enum Pending {
    /// Adds the context of statement `pc` to the error, and returns it.
    StatementError { block: ir::Block, pc: usize },
    /// Fails with a jump of offset 0 at statement `pc`.
    ZeroJump { block: ir::Block, pc: usize },
    /// Fails with an out-of-bounds instruction access.
    OutOfBounds { block: ir::Block },
}

/// Lowers one QuakeC function.
pub(crate) struct FunctionCompiler<'a, 'b> {
    b: FunctionBuilder<'b>,
    call_conv: CallConv,
    /// Everything that the code depends on. Nothing else is read, so that the code can be reused
    /// for any VM with the same inputs (see `JitCode::matches`).
    inputs: &'a CodeInputs,
    /// The function's index in the function table.
    index: i32,
    statements: &'a [Statement],
    frame: Range<usize>,

    ctx: ir::Value,
    frame_ptr: ir::Value,
    ret_ptr: ir::Value,
    globals: ir::Value,
    last_ret: ir::Value,
    /// Scratch memory for host accesses.
    host_tmp: ir::Value,
    /// Scratch memory for type conversions.
    cast_tmp: ir::Value,
    /// Scratch memory for the operands of helpers.
    arg_a: ir::Value,
    arg_b: ir::Value,
    /// Scratch memory for vectors (3 floats) and `u32` results.
    vec_tmp: ir::Value,
    out_tmp: ir::Value,

    /// The block of each basic block, by its first statement.
    blocks: Vec<Option<ir::Block>>,
    pending: Vec<Pending>,
    out_of_bounds: Option<ir::Block>,
    /// The statement being lowered, and its error block if it has one yet.
    pc: usize,
    error_block: Option<ir::Block>,
}

impl<'a, 'b> FunctionCompiler<'a, 'b> {
    /// Lowers `function`, one of the functions of `inputs`, into `b`, whose function has the
    /// [`signature`].
    pub(crate) fn compile(
        mut b: FunctionBuilder<'b>,
        call_conv: CallConv,
        inputs: &'a CodeInputs,
        function: QcFunctionRef<'a>,
        frontend_config: TargetFrontendConfig,
    ) {
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let [ctx, frame_ptr, ret_ptr] = b.block_params(entry).try_into().unwrap();

        let slot = |b: &mut FunctionBuilder<'_>, size| {
            let slot =
                b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, size, 3));
            b.ins().stack_addr(I64, slot, 0)
        };
        let last_ret = slot(&mut b, 3 * SLOT as u32);
        let host_tmp = slot(&mut b, SLOT as u32);
        let cast_tmp = slot(&mut b, SLOT as u32);
        let arg_a = slot(&mut b, SLOT as u32);
        let arg_b = slot(&mut b, SLOT as u32);
        let vec_tmp = slot(&mut b, SLOT as u32);
        let out_tmp = slot(&mut b, 8);
        // The globals belong to the VM that runs the code, rather than to the code, so that code
        // can be shared between VMs.
        let globals = b.ins().load(
            I64,
            MemFlagsData::trusted(),
            ctx,
            runtime::JitCtx::GLOBALS_OFFSET,
        );

        // Nothing has been returned yet, so the return value reads as zero.
        let zero = b.ins().iconst(I64, 0);
        for offset in (0..3 * SLOT).step_by(8) {
            b.ins()
                .store(MemFlagsData::trusted(), zero, last_ret, offset);
        }

        let statements = &function.body.statements[..];
        let mut compiler = Self {
            b,
            call_conv,
            inputs,
            index: function.def.index,
            statements,
            frame: function.frame_range(),
            ctx,
            frame_ptr,
            ret_ptr,
            globals,
            last_ret,
            host_tmp,
            cast_tmp,
            arg_a,
            arg_b,
            vec_tmp,
            out_tmp,
            blocks: vec![None; statements.len()],
            pending: Vec::new(),
            out_of_bounds: None,
            pc: 0,
            error_block: None,
        };
        compiler.body();
        compiler.finish(frontend_config);
    }

    fn body(&mut self) {
        let cfg = Cfg::new(self.statements);
        let len = self.statements.len();
        for range in cfg.blocks() {
            self.blocks[range.start] = Some(self.b.create_block());
        }

        let first = self.target(if len > 0 {
            Target::Stmt(0)
        } else {
            Target::OutOfBounds
        });
        self.b.ins().jump(first, &[]);

        for range in cfg.blocks() {
            let block = self.blocks[range.start].expect("every block has been created");
            self.b.switch_to_block(block);
            for pc in range.clone() {
                self.pc = pc;
                self.error_block = None;
                let statement = self.statements[pc];
                let exit = Exit::of(&statement, pc, len);
                self.statement(statement, exit);

                if pc + 1 == range.end
                    && let Exit::Next(target) = exit
                {
                    let target = self.target(target);
                    self.b.ins().jump(target, &[]);
                }
            }
        }
    }

    /// Emits the pending blocks and finishes the function.
    fn finish(mut self, frontend_config: TargetFrontendConfig) {
        for pending in std::mem::take(&mut self.pending) {
            match pending {
                Pending::StatementError { block, pc } => {
                    self.b.switch_to_block(block);
                    self.b.set_cold_block(block);
                    let status = self.context_error(pc);
                    self.b.ins().return_(&[status]);
                }
                Pending::ZeroJump { block, pc } => {
                    self.b.switch_to_block(block);
                    self.b.set_cold_block(block);
                    self.call_fail(fail::ZERO_JUMP, 0);
                    let status = self.context_error(pc);
                    self.b.ins().return_(&[status]);
                }
                Pending::OutOfBounds { block } => {
                    self.b.switch_to_block(block);
                    self.b.set_cold_block(block);
                    let status = self.call_fail(fail::OUT_OF_BOUNDS, 0);
                    self.b.ins().return_(&[status]);
                }
            }
        }

        self.b.seal_all_blocks();
        self.b.finalize(frontend_config);
    }

    // Helpers =====================================================================================

    /// Calls the helper at `function`, which takes `ctx` and then `args`, and returns a `u32`.
    fn call(&mut self, function: *const (), args: &[ir::Value]) -> ir::Value {
        let mut sig = ir::Signature::new(self.call_conv);
        sig.params.push(AbiParam::new(I64));
        for arg in args {
            sig.params
                .push(AbiParam::new(self.b.func.dfg.value_type(*arg)));
        }
        sig.returns.push(AbiParam::new(I32));
        let sig = self.b.import_signature(sig);

        let callee = self.b.ins().iconst(I64, function as usize as i64);
        let mut all_args = vec![self.ctx];
        all_args.extend_from_slice(args);
        let call = self.b.ins().call_indirect(sig, callee, &all_args);
        self.b.inst_results(call)[0]
    }

    fn iconst32(&mut self, value: u32) -> ir::Value {
        self.b.ins().iconst(I32, i64::from(value))
    }

    fn iconst64(&mut self, value: i64) -> ir::Value {
        self.b.ins().iconst(I64, value)
    }

    fn call_fail(&mut self, kind: u32, arg: i64) -> ir::Value {
        let kind = self.iconst32(kind);
        let arg = self.iconst64(arg);
        self.call(runtime::rt_fail as *const (), &[kind, arg])
    }

    fn context_error(&mut self, pc: usize) -> ir::Value {
        let function = self.iconst32(self.index as u32);
        let pc = self.iconst32(pc as u32);
        self.call(runtime::rt_stmt_context as *const (), &[function, pc])
    }

    /// The block that adds the current statement's context to an error and returns it.
    fn error_block(&mut self) -> ir::Block {
        if let Some(block) = self.error_block {
            return block;
        }
        let block = self.b.create_block();
        self.pending
            .push(Pending::StatementError { block, pc: self.pc });
        self.error_block = Some(block);
        block
    }

    /// Continues if `status` is OK, and fails the current statement otherwise.
    fn check(&mut self, status: ir::Value) {
        let error = self.error_block();
        let ok = self.b.create_block();
        self.b.ins().brif(status, error, &[], ok, &[]);
        self.b.switch_to_block(ok);
    }

    /// Fails the current statement with an error from [`runtime::rt_fail`]. The code after this is
    /// unreachable.
    fn fail(&mut self, kind: u32, arg: i64) {
        self.call_fail(kind, arg);
        let error = self.error_block();
        self.b.ins().jump(error, &[]);
        let unreachable = self.b.create_block();
        self.b.switch_to_block(unreachable);
    }

    fn fail_message(&mut self, message: &str) {
        let index = fail::MESSAGES
            .iter()
            .position(|m| *m == message)
            .expect("message is in `fail::MESSAGES`");
        self.fail(fail::MESSAGE, index as i64);
    }

    /// The block for a jump target.
    fn target(&mut self, target: Target) -> ir::Block {
        match target {
            Target::Stmt(pc) => self.blocks[pc].expect("jump targets start blocks"),
            Target::OutOfBounds => match self.out_of_bounds {
                Some(block) => block,
                None => {
                    let block = self.b.create_block();
                    self.pending.push(Pending::OutOfBounds { block });
                    self.out_of_bounds = Some(block);
                    block
                }
            },
            Target::ZeroOffset => {
                let block = self.b.create_block();
                self.pending.push(Pending::ZeroJump { block, pc: self.pc });
                block
            }
        }
    }

    // Memory ======================================================================================

    fn load_slot(&mut self, ptr: ir::Value, offset: i32) -> SlotVal {
        let flags = MemFlagsData::trusted();
        SlotVal {
            tag: self.b.ins().load(I32, flags, ptr, offset + TAG),
            aux: self.b.ins().load(I32, flags, ptr, offset + AUX),
            bits: self.b.ins().load(I64, flags, ptr, offset + BITS),
        }
    }

    fn store_slot(&mut self, value: SlotVal, ptr: ir::Value, offset: i32) {
        let flags = MemFlagsData::trusted();
        self.b.ins().store(flags, value.tag, ptr, offset + TAG);
        self.b.ins().store(flags, value.aux, ptr, offset + AUX);
        self.b.ins().store(flags, value.bits, ptr, offset + BITS);
    }

    /// A slot whose value doesn't matter, for unreachable code.
    fn dummy(&mut self) -> SlotVal {
        let zero32 = self.iconst32(0);
        let zero64 = self.iconst64(0);
        SlotVal {
            tag: zero32,
            aux: zero32,
            bits: zero64,
        }
    }

    /// The address of `mem`, as a base and an offset.
    fn mem_addr(&self, mem: Mem) -> Option<(ir::Value, i32)> {
        let offset = |index: usize| i32::try_from(index).ok()?.checked_mul(SLOT);
        match mem {
            Mem::Return(i) => Some((self.last_ret, offset(i)?)),
            Mem::Local(i) => Some((self.frame_ptr, offset(i)?)),
            Mem::Global(i) => Some((self.globals, offset(i)?)),
            Mem::OutOfRange(_) => None,
        }
    }

    /// The address of `mem` as a pointer, or null if it's out of range (for host fallbacks).
    fn mem_ptr(&mut self, mem: Mem) -> ir::Value {
        match self.mem_addr(mem) {
            Some((base, offset)) => self.b.ins().iadd_imm_s(base, i64::from(offset)),
            None => self.iconst64(0),
        }
    }

    fn resolve_index(&self, index: usize, access: Access) -> Loc {
        resolve_index(index, access, &self.frame, self.inputs)
    }

    /// Reads the scalar at operand `addr`, like `ExecutionCtx::get_scalar::<VmScalar>`.
    fn read(&mut self, addr: i16) -> SlotVal {
        match resolve(addr, Access::Read, &self.frame, self.inputs) {
            Loc::Negative => {
                self.fail(fail::NEGATIVE_ADDRESS, addr.into());
                self.dummy()
            }
            loc => self.read_loc(loc, false),
        }
    }

    /// Reads the scalar at `index`.
    fn read_index(&mut self, index: usize) -> SlotVal {
        let loc = self.resolve_index(index, Access::Read);
        self.read_loc(loc, false)
    }

    /// Reads the scalar at `loc`. If `swallow`, errors read as `void`.
    fn read_loc(&mut self, loc: Loc, swallow: bool) -> SlotVal {
        match loc {
            Loc::Negative => unreachable!("negative addresses are handled by callers"),
            Loc::Mem(mem) => match self.mem_addr(mem) {
                Some((base, offset)) => self.load_slot(base, offset),
                None => {
                    let Mem::OutOfRange(addr) = mem else {
                        unreachable!("only out-of-range memory has no address")
                    };
                    self.fail(fail::GLOBAL_OUT_OF_RANGE, addr as i64);
                    self.dummy()
                }
            },
            Loc::Host { addr, fallback } => {
                let addr = self.iconst64(addr as i64);
                let fallback = self.mem_ptr(fallback);
                let swallow = self.iconst32(swallow.into());
                let status = self.call(
                    runtime::rt_host_get as *const (),
                    &[addr, fallback, self.host_tmp, swallow],
                );
                self.check(status);
                self.load_slot(self.host_tmp, 0)
            }
        }
    }

    /// Stores `value` at operand `addr`, like `ExecutionCtx::set`.
    fn write(&mut self, addr: i16, value: SlotVal) {
        match usize::try_from(addr) {
            Ok(index) => self.write_index(index, value),
            Err(_) => self.fail(fail::NEGATIVE_ADDRESS, addr.into()),
        }
    }

    fn write_index(&mut self, index: usize, value: SlotVal) {
        match self.resolve_index(index, Access::Write) {
            Loc::Negative => unreachable!("indices aren't negative"),
            Loc::Mem(mem) => match self.mem_addr(mem) {
                Some((base, offset)) => self.store_slot(value, base, offset),
                None => self.fail(fail::GLOBAL_OUT_OF_RANGE, index as i64),
            },
            Loc::Host { addr, fallback } => {
                self.store_slot(value, self.host_tmp, 0);
                let addr = self.iconst64(addr as i64);
                let fallback = self.mem_ptr(fallback);
                let status = self.call(
                    runtime::rt_host_set as *const (),
                    &[addr, self.host_tmp, fallback],
                );
                self.check(status);
            }
        }
    }

    // Types =======================================================================================

    /// Converts `value` to the canonical representation of type `ty` (see [`runtime::rt_cast`]).
    fn cast(&mut self, value: SlotVal, ty: u32) -> SlotVal {
        let fast = match ty {
            // Both representations of strings and functions are accepted.
            tag::STRING_ID | tag::FUNC_INDEX => {
                let rel = self.b.ins().iadd_imm_s(value.tag, -i64::from(ty));
                self.b
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, rel, 1)
            }
            _ => self
                .b
                .ins()
                .icmp_imm_s(IntCC::Equal, value.tag, i64::from(ty)),
        };

        let slow = self.b.create_block();
        let done = self.b.create_block();
        let tag = self.b.append_block_param(done, I32);
        let aux = self.b.append_block_param(done, I32);
        let bits = self.b.append_block_param(done, I64);
        self.b.ins().brif(
            fast,
            done,
            &[
                BlockArg::Value(value.tag),
                BlockArg::Value(value.aux),
                BlockArg::Value(value.bits),
            ],
            slow,
            &[],
        );

        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        self.store_slot(value, self.cast_tmp, 0);
        let ty = self.iconst32(ty);
        let status = self.call(runtime::rt_cast as *const (), &[self.cast_tmp, ty]);
        self.check(status);
        let cast = self.load_slot(self.cast_tmp, 0);
        self.b.ins().jump(
            done,
            &[
                BlockArg::Value(cast.tag),
                BlockArg::Value(cast.aux),
                BlockArg::Value(cast.bits),
            ],
        );

        self.b.switch_to_block(done);
        SlotVal { tag, aux, bits }
    }

    fn read_typed(&mut self, addr: i16, ty: u32) -> SlotVal {
        let value = self.read(addr);
        self.cast(value, ty)
    }

    /// The float in the payload of a float slot.
    fn payload_f32(&mut self, bits: ir::Value) -> ir::Value {
        let bits = self.b.ins().ireduce(I32, bits);
        self.b.ins().bitcast(F32, MemFlagsData::new(), bits)
    }

    fn read_f32(&mut self, addr: i16) -> ir::Value {
        let value = self.read_typed(addr, tag::FLOAT);
        self.payload_f32(value.bits)
    }

    fn read_f32_index(&mut self, index: usize) -> ir::Value {
        let value = self.read_index(index);
        let value = self.cast(value, tag::FLOAT);
        self.payload_f32(value.bits)
    }

    fn float_slot(&mut self, value: ir::Value) -> SlotVal {
        let bits = self.b.ins().bitcast(I32, MemFlagsData::new(), value);
        SlotVal {
            tag: self.iconst32(tag::FLOAT),
            aux: self.iconst32(0),
            bits: self.b.ins().uextend(I64, bits),
        }
    }

    /// A float slot holding 1 if `cond` is true, otherwise 0.
    fn bool_slot(&mut self, cond: ir::Value) -> SlotVal {
        let one = self.b.ins().f32const(1.);
        let zero = self.b.ins().f32const(0.);
        let value = self.b.ins().select(cond, one, zero);
        self.float_slot(value)
    }

    /// Tests `value` with [`runtime::rt_truth`]'s `mode`, returning a boolean.
    fn truth(&mut self, value: SlotVal, mode: u32) -> ir::Value {
        // Only temporary strings and extern functions need to be looked up.
        let is_temp = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, value.tag, i64::from(tag::STRING_TEMP));
        let is_extern =
            self.b
                .ins()
                .icmp_imm_s(IntCC::Equal, value.tag, i64::from(tag::FUNC_EXTERN));
        let slow_path = self.b.ins().bor(is_temp, is_extern);

        let slow = self.b.create_block();
        let fast = self.b.create_block();
        let done = self.b.create_block();
        let result = self.b.append_block_param(done, I8);
        self.b.ins().brif(slow_path, slow, &[], fast, &[]);

        self.b.switch_to_block(fast);
        let is_zero = self.b.ins().icmp_imm_s(IntCC::Equal, value.bits, 0);
        let fast_result = match mode {
            truth::IS_NULL => is_zero,
            _ => {
                // Floats (and untyped words, read as floats) compare by value, so `-0.0` is false.
                let is_float =
                    self.b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, value.tag, i64::from(tag::FLOAT));
                let is_bits =
                    self.b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, value.tag, i64::from(tag::BITS));
                let float_like = self.b.ins().bor(is_float, is_bits);
                let float = self.payload_f32(value.bits);
                let zero = self.b.ins().f32const(0.);
                let float_zero = self.b.ins().fcmp(FloatCC::Equal, float, zero);
                self.b.ins().select(float_like, float_zero, is_zero)
            }
        };
        self.b.ins().jump(done, &[BlockArg::Value(fast_result)]);

        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        self.store_slot(value, self.cast_tmp, 0);
        let mode = self.iconst32(mode);
        let status = self.call(
            runtime::rt_truth as *const (),
            &[self.cast_tmp, mode, self.out_tmp],
        );
        self.check(status);
        let out = self
            .b
            .ins()
            .load(I32, MemFlagsData::trusted(), self.out_tmp, 0);
        let slow_result = self.b.ins().icmp_imm_s(IntCC::NotEqual, out, 0);
        self.b.ins().jump(done, &[BlockArg::Value(slow_result)]);

        self.b.switch_to_block(done);
        result
    }

    /// Calls a helper that writes a `u32` boolean to `out_tmp`, returning it as a boolean.
    fn call_bool(&mut self, function: *const (), args: &[ir::Value]) -> ir::Value {
        let mut args = args.to_vec();
        args.push(self.out_tmp);
        let status = self.call(function, &args);
        self.check(status);
        let out = self
            .b
            .ins()
            .load(I32, MemFlagsData::trusted(), self.out_tmp, 0);
        self.b.ins().icmp_imm_s(IntCC::NotEqual, out, 0)
    }

    // Vectors =====================================================================================

    fn load_vec(&mut self, ptr: ir::Value) -> [ir::Value; 3] {
        let flags = MemFlagsData::trusted();
        [0, 4, 8].map(|offset| self.b.ins().load(F32, flags, ptr, offset))
    }

    /// Reads the vector at operand `addr`, like `ExecutionCtx::get_vec3`.
    fn read_vec(&mut self, addr: i16) -> [ir::Value; 3] {
        let Ok(index) = usize::try_from(addr) else {
            self.fail(fail::NEGATIVE_ADDRESS, addr.into());
            let zero = self.b.ins().f32const(0.);
            return [zero; 3];
        };

        if !self.inputs.is_host(index) {
            return [0, 1, 2].map(|i| self.read_f32_index(index + i));
        }

        // A vector is only provided by the host as a whole if it starts at a host address.
        let addr = self.iconst64(index as i64);
        let status = self.call(runtime::rt_host_get_vec as *const (), &[addr, self.vec_tmp]);
        let whole = self.b.create_block();
        let not_whole = self.b.create_block();
        let components = self.b.create_block();
        let done = self.b.create_block();
        let result = [(); 3].map(|()| self.b.append_block_param(done, F32));

        let is_ok = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, status, i64::from(runtime::status::OK));
        self.b.ins().brif(is_ok, whole, &[], not_whole, &[]);

        self.b.switch_to_block(whole);
        let vec = self.load_vec(self.vec_tmp);
        self.b.ins().jump(done, &vec.map(BlockArg::Value));

        self.b.switch_to_block(not_whole);
        let is_error = self.b.ins().icmp_imm_s(
            IntCC::NotEqual,
            status,
            i64::from(runtime::status::UNHANDLED),
        );
        let error = self.error_block();
        self.b.ins().brif(is_error, error, &[], components, &[]);

        self.b.switch_to_block(components);
        let vec = [0, 1, 2].map(|i| self.read_f32_index(index + i));
        self.b.ins().jump(done, &vec.map(BlockArg::Value));

        self.b.switch_to_block(done);
        result
    }

    /// Stores a vector at operand `addr`, like `ExecutionCtx::set_vec3`.
    fn write_vec(&mut self, addr: i16, vec: [ir::Value; 3]) {
        let Ok(index) = usize::try_from(addr) else {
            return self.fail(fail::NEGATIVE_ADDRESS, addr.into());
        };

        let write_components = |this: &mut Self| {
            for (i, value) in vec.into_iter().enumerate() {
                let slot = this.float_slot(value);
                this.write_index(index + i, slot);
            }
        };

        if !self.inputs.is_host(index) {
            return write_components(self);
        }

        let addr = self.iconst64(index as i64);
        let status = self.call(
            runtime::rt_host_set_vec as *const (),
            &[addr, vec[0], vec[1], vec[2]],
        );
        let not_whole = self.b.create_block();
        let components = self.b.create_block();
        let done = self.b.create_block();

        let is_ok = self
            .b
            .ins()
            .icmp_imm_s(IntCC::Equal, status, i64::from(runtime::status::OK));
        self.b.ins().brif(is_ok, done, &[], not_whole, &[]);

        self.b.switch_to_block(not_whole);
        let is_error = self.b.ins().icmp_imm_s(
            IntCC::NotEqual,
            status,
            i64::from(runtime::status::UNHANDLED),
        );
        let error = self.error_block();
        self.b.ins().brif(is_error, error, &[], components, &[]);

        self.b.switch_to_block(components);
        write_components(self);
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(done);
    }

    // Statements ==================================================================================

    fn statement(&mut self, statement: Statement, exit: Exit) {
        use Opcode as O;

        let Statement {
            opcode,
            arg1: a,
            arg2: b,
            arg3: c,
        } = statement;

        match opcode {
            O::MulF | O::Div | O::AddF | O::SubF => {
                let x = self.read_f32(a);
                let y = self.read_f32(b);
                let result = match opcode {
                    O::MulF => self.b.ins().fmul(x, y),
                    O::Div => self.b.ins().fdiv(x, y),
                    O::AddF => self.b.ins().fadd(x, y),
                    _ => self.b.ins().fsub(x, y),
                };
                let result = self.float_slot(result);
                self.write(c, result);
            }
            O::MulV => {
                let [x1, y1, z1] = self.read_vec(a);
                let [x2, y2, z2] = self.read_vec(b);
                let x = self.b.ins().fmul(x1, x2);
                let y = self.b.ins().fmul(y1, y2);
                let z = self.b.ins().fmul(z1, z2);
                let xy = self.b.ins().fadd(x, y);
                let dot = self.b.ins().fadd(xy, z);
                let result = self.float_slot(dot);
                self.write(c, result);
            }
            O::MulFV | O::MulVF => {
                let (f, v) = if opcode == O::MulFV {
                    let f = self.read_f32(a);
                    (f, self.read_vec(b))
                } else {
                    let v = self.read_vec(a);
                    (self.read_f32(b), v)
                };
                let result = v.map(|v| self.b.ins().fmul(f, v));
                self.write_vec(c, result);
            }
            O::AddV | O::SubV => {
                let v1 = self.read_vec(a);
                let v2 = self.read_vec(b);
                let result = [0, 1, 2].map(|i| match opcode {
                    O::AddV => self.b.ins().fadd(v1[i], v2[i]),
                    _ => self.b.ins().fsub(v1[i], v2[i]),
                });
                self.write_vec(c, result);
            }
            O::EqF | O::NeF | O::Le | O::Ge | O::Lt | O::Gt => {
                let x = self.read_f32(a);
                let y = self.read_f32(b);
                let cond = match opcode {
                    O::EqF => FloatCC::Equal,
                    O::NeF => FloatCC::NotEqual,
                    O::Le => FloatCC::LessThanOrEqual,
                    O::Ge => FloatCC::GreaterThanOrEqual,
                    O::Lt => FloatCC::LessThan,
                    _ => FloatCC::GreaterThan,
                };
                let result = self.b.ins().fcmp(cond, x, y);
                let result = self.bool_slot(result);
                self.write(c, result);
            }
            O::EqV | O::NeV => {
                let v1 = self.read_vec(a);
                let v2 = self.read_vec(b);
                let [x, y, z] = [0, 1, 2].map(|i| self.b.ins().fcmp(FloatCC::Equal, v1[i], v2[i]));
                let xy = self.b.ins().band(x, y);
                let mut eq = self.b.ins().band(xy, z);
                if opcode == O::NeV {
                    eq = self.b.ins().bxor_imm_u(eq, 1);
                }
                let result = self.bool_slot(eq);
                self.write(c, result);
            }
            O::EqS | O::NeS => {
                let s1 = self.read_typed(a, tag::STRING_ID);
                self.store_slot(s1, self.arg_a, 0);
                let s2 = self.read_typed(b, tag::STRING_ID);
                self.store_slot(s2, self.arg_b, 0);
                let mut eq = self.call_bool(
                    runtime::rt_string_eq as *const (),
                    &[self.arg_a, self.arg_b],
                );
                if opcode == O::NeS {
                    eq = self.b.ins().bxor_imm_u(eq, 1);
                }
                let result = self.bool_slot(eq);
                self.write(c, result);
            }
            O::EqEnt | O::NeEnt => {
                let e1 = self.read_typed(a, tag::ENTITY);
                let e2 = self.read_typed(b, tag::ENTITY);
                let cond = if opcode == O::EqEnt {
                    IntCC::Equal
                } else {
                    IntCC::NotEqual
                };
                let result = self.b.ins().icmp(cond, e1.bits, e2.bits);
                let result = self.bool_slot(result);
                self.write(c, result);
            }
            O::EqFnc | O::NeFnc => {
                let f1 = self.read_typed(a, tag::FUNC_INDEX);
                let f2 = self.read_typed(b, tag::FUNC_INDEX);
                let mut eq = self.func_eq(f1, f2);
                if opcode == O::NeFnc {
                    eq = self.b.ins().bxor_imm_u(eq, 1);
                }
                let result = self.bool_slot(eq);
                self.write(c, result);
            }
            O::LoadF | O::LoadS | O::LoadEnt | O::LoadFld | O::LoadFnc => {
                let ent = self.read_typed(a, tag::ENTITY);
                let field = self.read_typed(b, tag::FIELD);
                let status = self.call(
                    runtime::rt_load_field as *const (),
                    &[ent.bits, field.bits, self.host_tmp],
                );
                self.check(status);
                let value = self.load_slot(self.host_tmp, 0);
                self.write(c, value);
            }
            O::LoadV => {
                let ent = self.read_typed(a, tag::ENTITY);
                let field = self.read_typed(b, tag::FIELD);
                let status = self.call(
                    runtime::rt_load_field_vec as *const (),
                    &[ent.bits, field.bits, self.vec_tmp],
                );
                self.check(status);
                let vec = self.load_vec(self.vec_tmp);
                self.write_vec(c, vec);
            }
            O::Address => {
                let ent = self.read_typed(a, tag::ENTITY);
                let field = self.read_typed(b, tag::FIELD);
                let value = SlotVal {
                    tag: self.iconst32(tag::ENTITY_FIELD),
                    aux: self.b.ins().ireduce(I32, field.bits),
                    bits: ent.bits,
                };
                self.write(c, value);
            }
            O::StoreF | O::StoreS | O::StoreEnt | O::StoreFld | O::StoreFnc => {
                let value = self.read(a);
                self.write(b, value);
            }
            O::StoreV => self.store_v(a, b, c),
            O::StorePF | O::StorePS | O::StorePEnt | O::StorePFld | O::StorePFnc => {
                if c != 0 {
                    return self.fail_message("storep_f: nonzero arg3");
                }
                let ty = match opcode {
                    O::StorePF => tag::FLOAT,
                    O::StorePS => tag::STRING_ID,
                    O::StorePEnt => tag::ENTITY,
                    O::StorePFld => tag::FIELD,
                    _ => tag::FUNC_INDEX,
                };
                let value = self.read_typed(a, ty);
                self.store_slot(value, self.arg_a, 0);
                let status = self.call(runtime::rt_prepare_value as *const (), &[self.arg_a]);
                self.check(status);
                let field = self.read_typed(b, tag::ENTITY_FIELD);
                self.store_slot(field, self.arg_b, 0);
                let status = self.call(runtime::rt_store_field as *const (), &[self.arg_b]);
                self.check(status);
            }
            O::StorePV => {
                if c != 0 {
                    return self.fail_message("storep_f: nonzero arg3");
                }
                let [x, y, z] = self.read_vec(a);
                let field = self.read_typed(b, tag::ENTITY_FIELD);
                self.store_slot(field, self.arg_b, 0);
                let status = self.call(
                    runtime::rt_store_field_vec as *const (),
                    &[x, y, z, self.arg_b],
                );
                self.check(status);
            }
            O::NotF | O::NotEnt | O::NotFnc => {
                if b != 0 {
                    return self.fail_message(match opcode {
                        O::NotF => "Nonzero arg2 to NOT_F",
                        O::NotEnt => "Nonzero arg2 to NOT_ENT",
                        _ => "Nonzero arg2 to NOT_FNC",
                    });
                }
                let value = self.read(a);
                let result = self.truth(value, truth::IS_FALSE);
                let result = self.bool_slot(result);
                self.write(c, result);
            }
            O::NotV => {
                if b != 0 {
                    return self.fail_message("Nonzero arg2 to NOT_V");
                }
                let vec = self.read_vec(a);
                let zero = self.b.ins().f32const(0.);
                let [x, y, z] = vec.map(|v| self.b.ins().fcmp(FloatCC::Equal, v, zero));
                let xy = self.b.ins().band(x, y);
                let result = self.b.ins().band(xy, z);
                let result = self.bool_slot(result);
                self.write(c, result);
            }
            O::NotS => {
                if b != 0 {
                    return self.fail_message("Nonzero arg2 to NOT_S");
                }
                let s = self.read_typed(a, tag::STRING_ID);
                self.store_slot(s, self.arg_a, 0);
                let result = self.call_bool(runtime::rt_string_not as *const (), &[self.arg_a]);
                let result = self.bool_slot(result);
                self.write(c, result);
            }
            O::And | O::Or => {
                let x = self.read(a);
                let y = self.read(b);
                let x_false = self.truth(x, truth::IS_FALSE);
                let y_false = self.truth(y, truth::IS_FALSE);
                let result = if opcode == O::And {
                    // !x_false && !y_false
                    let either = self.b.ins().bor(x_false, y_false);
                    self.b.ins().bxor_imm_u(either, 1)
                } else {
                    // !x_false || !y_false
                    let both = self.b.ins().band(x_false, y_false);
                    self.b.ins().bxor_imm_u(both, 1)
                };
                let result = self.bool_slot(result);
                self.write(c, result);
            }
            O::BitAnd | O::BitOr => {
                let x = self.read_f32(a);
                let y = self.read_f32(b);
                // Rust's `as i32` saturates, and maps NaN to 0.
                let x = self.b.ins().fcvt_to_sint_sat(I32, x);
                let y = self.b.ins().fcvt_to_sint_sat(I32, y);
                let result = if opcode == O::BitAnd {
                    self.b.ins().band(x, y)
                } else {
                    self.b.ins().bor(x, y)
                };
                let result = self.b.ins().fcvt_from_sint(F32, result);
                let result = self.float_slot(result);
                self.write(c, result);
            }
            O::State => {
                let frame = self.read_f32(a);
                let think = self.read_typed(b, tag::FUNC_INDEX);
                self.store_slot(think, self.arg_a, 0);
                let status = self.call(runtime::rt_state as *const (), &[frame, self.arg_a]);
                self.check(status);
            }
            O::Call0
            | O::Call1
            | O::Call2
            | O::Call3
            | O::Call4
            | O::Call5
            | O::Call6
            | O::Call7
            | O::Call8 => {
                let function = self.read_typed(a, tag::FUNC_INDEX);
                self.store_slot(function, self.arg_a, 0);
                let num_args = self.iconst32(opcode as u32 - O::Call0 as u32);
                let caller = self.iconst32(self.index as u32);
                let pc = self.iconst32(self.pc as u32);
                let status = self.call(
                    runtime::rt_call as *const (),
                    &[
                        self.arg_a,
                        num_args,
                        caller,
                        pc,
                        self.frame_ptr,
                        self.last_ret,
                    ],
                );
                self.check(status);
            }
            O::Done | O::Return => self.return_(a),
            O::Goto => {
                let Exit::Goto(target) = exit else {
                    unreachable!("GOTO exits with a jump")
                };
                let target = self.target(target);
                self.b.ins().jump(target, &[]);
            }
            O::If | O::IfNot => {
                let Exit::Branch { taken, not_taken } = exit else {
                    unreachable!("IF exits with a branch")
                };
                let value = self.read(a);
                let is_null = self.truth(value, truth::IS_NULL);
                let taken = self.target(taken);
                let not_taken = self.target(not_taken);
                // `IF` jumps if the value isn't null, `IFNOT` if it is.
                let (if_null, if_not_null) = match opcode {
                    O::If => (not_taken, taken),
                    _ => (taken, not_taken),
                };
                self.b.ins().brif(is_null, if_null, &[], if_not_null, &[]);
            }
        }
    }

    /// Whether two functions (in their canonical representation) are equal.
    fn func_eq(&mut self, f1: SlotVal, f2: SlotVal) -> ir::Value {
        let index = i64::from(tag::FUNC_INDEX);
        let is_index1 = self.b.ins().icmp_imm_s(IntCC::Equal, f1.tag, index);
        let is_index2 = self.b.ins().icmp_imm_s(IntCC::Equal, f2.tag, index);
        let both_indices = self.b.ins().band(is_index1, is_index2);

        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        let result = self.b.append_block_param(done, I8);
        self.b.ins().brif(both_indices, fast, &[], slow, &[]);

        self.b.switch_to_block(fast);
        let eq = self.b.ins().icmp(IntCC::Equal, f1.bits, f2.bits);
        self.b.ins().jump(done, &[BlockArg::Value(eq)]);

        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        self.store_slot(f1, self.arg_a, 0);
        self.store_slot(f2, self.arg_b, 0);
        let eq = self.call_bool(runtime::rt_func_eq as *const (), &[self.arg_a, self.arg_b]);
        self.b.ins().jump(done, &[BlockArg::Value(eq)]);

        self.b.switch_to_block(done);
        result
    }

    /// `STORE_V`, like `ExecutionCtx::op_store_v`.
    fn store_v(&mut self, src: i16, dst: i16, unused: i16) {
        if unused != 0 {
            return self.fail_message("Nonzero arg3 to STORE_V");
        }

        // A vector provided by the host is read or written as a whole, so it needs a typed copy.
        let is_host = |addr: i16| usize::try_from(addr).is_ok_and(|addr| self.inputs.is_host(addr));
        // Parameter slots are never host globals, even if the host claims them.
        if !PARAMETER_SLOTS.contains(&dst) && (is_host(src) || is_host(dst)) {
            let vec = self.read_vec(src);
            return self.write_vec(dst, vec);
        }

        // Other values are copied untyped.
        for i in 0..3 {
            let value = self.read(src.wrapping_add(i));
            self.write(dst.wrapping_add(i), value);
        }
    }

    /// `RETURN` and `DONE`, like `ExecutionCtx::op_return`.
    fn return_(&mut self, addr: i16) {
        for i in 0..3 {
            // `RETURN` always copies three words, even for scalars, so the last two can be past
            // the end of the globals, which reads as `void`. Errors also read as `void`.
            let value = match usize::try_from(addr.wrapping_add(i)) {
                Ok(index) if index < self.inputs.len() => {
                    let loc = self.resolve_index(index, Access::Read);
                    self.read_loc(loc, true)
                }
                _ => {
                    let void = self.dummy();
                    SlotVal {
                        tag: self.iconst32(tag::VOID),
                        ..void
                    }
                }
            };
            self.store_slot(value, self.ret_ptr, i32::from(i) * SLOT);
        }

        let ok = self.iconst32(runtime::status::OK);
        self.b.ins().return_(&[ok]);
    }
}
