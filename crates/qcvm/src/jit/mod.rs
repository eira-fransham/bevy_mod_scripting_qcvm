//! The Cranelift JIT backend, see [`Backend::Jit`](crate::Backend::Jit).

use cranelift_codegen::settings::{self, Configurable as _};
use cranelift_jit::{JITBuilder, JITModule};

/// Creates an empty JIT module for the host machine.
fn new_module() -> anyhow::Result<JITModule> {
    let mut flags = settings::builder();
    flags.set("opt_level", "speed")?;
    // Native stack overflow would be a crash, so probe large frames as a backstop to the call
    // depth limit.
    flags.enable("enable_probestack")?;
    let isa = cranelift_native::builder()
        .map_err(|e| anyhow::format_err!("The JIT backend doesn't support this machine: {e}"))?
        .finish(settings::Flags::new(flags))?;

    Ok(JITModule::new(JITBuilder::with_isa(
        isa,
        cranelift_module::default_libcall_names(),
    )))
}

#[cfg(test)]
mod tests {
    use cranelift_codegen::ir::{AbiParam, InstBuilder as _, types};
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
    use cranelift_module::{Linkage, Module as _};

    /// Cranelift can generate and run code on this machine.
    #[test]
    fn smoke() {
        let mut module = super::new_module().unwrap();
        let mut ctx = module.make_context();
        ctx.func.signature.params.push(AbiParam::new(types::F32));
        ctx.func.signature.returns.push(AbiParam::new(types::F32));
        let id = module
            .declare_function("double", Linkage::Local, &ctx.func.signature)
            .unwrap();

        let mut fctx = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
        let block = b.create_block();
        b.append_block_params_for_function_params(block);
        b.switch_to_block(block);
        b.seal_block(block);
        let x = b.block_params(block)[0];
        let y = b.ins().fadd(x, x);
        b.ins().return_(&[y]);
        b.finalize(module.target_config());

        module.define_function(id, &mut ctx).unwrap();
        module.finalize_definitions().unwrap();
        let code = module.get_finalized_function(id);
        // SAFETY: the function was declared with this signature.
        let double: extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(code) };
        assert_eq!(double(1.25), 2.5);
    }
}
