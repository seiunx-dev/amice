//! Expand `llvm.ucmp` / `llvm.scmp` into compares and a select.
//!
//! The VM has no handler for the three-way compare intrinsics, and rustc emits them for
//! every `Ord::cmp` on integers. The expansion is what the backend would produce anyway.

use amice_plugin::inkwell::llvm_sys::LLVMIntPredicate;
use amice_plugin::inkwell::llvm_sys::LLVMTypeKind;
use amice_plugin::inkwell::llvm_sys::core::{
    LLVMBuildICmp, LLVMBuildSelect, LLVMBuildZExt, LLVMConstAllOnes, LLVMCreateBuilderInContext, LLVMDisposeBuilder,
    LLVMGetCalledValue, LLVMGetOperand, LLVMGetTypeContext, LLVMGetTypeKind, LLVMGetValueName2,
    LLVMInstructionEraseFromParent, LLVMPositionBuilderBefore, LLVMReplaceAllUsesWith, LLVMTypeOf,
};
use amice_plugin::inkwell::values::{AsValueRef, FunctionValue, InstructionOpcode};

/// Returns how many calls were expanded.
pub(super) fn expand_three_way_compares(function: FunctionValue<'_>) -> usize {
    let mut calls = Vec::new();
    for block in function.get_basic_blocks() {
        for instruction in block.get_instructions() {
            if instruction.get_opcode() != InstructionOpcode::Call {
                continue;
            }
            let call = instruction.as_value_ref();
            // SAFETY: `call` is a live call instruction; the callee name is copied.
            let signed = unsafe {
                let mut length = 0;
                let name = LLVMGetValueName2(LLVMGetCalledValue(call), &mut length);
                if name.is_null() {
                    continue;
                }
                let name = std::slice::from_raw_parts(name.cast::<u8>(), length);
                let scalar = LLVMGetTypeKind(LLVMTypeOf(call)) == LLVMTypeKind::LLVMIntegerTypeKind
                    && LLVMGetTypeKind(LLVMTypeOf(LLVMGetOperand(call, 0))) == LLVMTypeKind::LLVMIntegerTypeKind;
                match (scalar, name.starts_with(b"llvm.scmp."), name.starts_with(b"llvm.ucmp.")) {
                    (true, true, _) => true,
                    (true, _, true) => false,
                    _ => continue,
                }
            };
            calls.push((call, signed));
        }
    }

    for &(call, signed) in &calls {
        let (less, greater) = if signed {
            (LLVMIntPredicate::LLVMIntSLT, LLVMIntPredicate::LLVMIntSGT)
        } else {
            (LLVMIntPredicate::LLVMIntULT, LLVMIntPredicate::LLVMIntUGT)
        };
        // SAFETY: `call` is live until it is erased at the end of this block, and its two
        // arguments are scalar integers of one type.
        unsafe {
            let result_type = LLVMTypeOf(call);
            let builder = LLVMCreateBuilderInContext(LLVMGetTypeContext(result_type));
            LLVMPositionBuilderBefore(builder, call);
            let (lhs, rhs) = (LLVMGetOperand(call, 0), LLVMGetOperand(call, 1));
            let is_less = LLVMBuildICmp(builder, less, lhs, rhs, c"".as_ptr());
            let is_greater = LLVMBuildICmp(builder, greater, lhs, rhs, c"".as_ptr());
            let positive = LLVMBuildZExt(builder, is_greater, result_type, c"".as_ptr());
            let result = LLVMBuildSelect(builder, is_less, LLVMConstAllOnes(result_type), positive, c"".as_ptr());
            LLVMDisposeBuilder(builder);
            LLVMReplaceAllUsesWith(call, result);
            LLVMInstructionEraseFromParent(call);
        }
    }
    calls.len()
}
