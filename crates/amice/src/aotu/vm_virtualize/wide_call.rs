//! Route calls that have more arguments than the VM's native call bridge can pass.
//!
//! The bridge passes eight argument slots. A wider call is rewritten to store its arguments
//! into a buffer on the caller's stack and to call a native thunk with the address of that
//! buffer. The thunk loads the arguments and makes the original call, with the original
//! calling convention and attributes, and returns its result.

use amice_plugin::inkwell::llvm_sys::core::{
    LLVMAddAttributeAtIndex, LLVMAddFunction, LLVMAppendBasicBlockInContext, LLVMArrayType2, LLVMBuildAlloca,
    LLVMBuildCall2, LLVMBuildInBoundsGEP2, LLVMBuildLoad2, LLVMBuildRet, LLVMBuildRetVoid, LLVMBuildStore,
    LLVMConstInt, LLVMCreateBuilderInContext, LLVMCreateEnumAttribute, LLVMDeleteFunction, LLVMDisposeBuilder,
    LLVMFunctionType, LLVMGetCallSiteEnumAttribute, LLVMGetCalledFunctionType, LLVMGetCalledValue,
    LLVMGetEnumAttributeAtIndex, LLVMGetEnumAttributeKindForName, LLVMGetFirstUse, LLVMGetNumArgOperands,
    LLVMGetNumOperandBundles, LLVMGetNumOperands, LLVMGetOperand, LLVMGetParam, LLVMGetReturnType, LLVMGetTailCallKind,
    LLVMGetTypeContext, LLVMGetTypeKind, LLVMGetValueName2, LLVMInsertIntoBuilderWithName, LLVMInstructionClone,
    LLVMInstructionEraseFromParent, LLVMInt8TypeInContext, LLVMInt64TypeInContext, LLVMIsAConstant, LLVMIsAFunction,
    LLVMIsAInlineAsm, LLVMIsFunctionVarArg, LLVMPointerTypeInContext, LLVMPositionBuilderAtEnd,
    LLVMPositionBuilderBefore, LLVMReplaceAllUsesWith, LLVMSetAlignment, LLVMSetLinkage, LLVMSetOperand, LLVMTypeOf,
};
use amice_plugin::inkwell::llvm_sys::debuginfo::LLVMInstructionSetDebugLoc;
use amice_plugin::inkwell::llvm_sys::prelude::{LLVMBuilderRef, LLVMContextRef, LLVMTypeRef, LLVMValueRef};
use amice_plugin::inkwell::llvm_sys::target::{LLVMABIAlignmentOfType, LLVMABISizeOfType, LLVMGetModuleDataLayout};
use amice_plugin::inkwell::llvm_sys::{LLVMLinkage, LLVMTailCallKind, LLVMTypeKind};
use amice_plugin::inkwell::module::Module;
use amice_plugin::inkwell::values::{AsValueRef, FunctionValue, InstructionOpcode};
use amice_vm::NATIVE_CALL_MAX_ARGS;

const THUNK_NAME: &std::ffi::CStr = c"amice_vm_wide_call";

/// Parameter attributes that tie an argument to the caller's own stack layout.
const STACK_BOUND_ATTRIBUTES: [&str; 5] = ["inalloca", "preallocated", "swifterror", "swiftself", "swiftasync"];

/// An operand of the call that the thunk reads from the buffer, and where it is kept.
///
/// The operand is named by its index and read when its call is rewritten: by then an earlier
/// rewrite may have replaced it, when it was the result of another wide call.
struct Packed {
    operand: u32,
    offset: u64,
    align: u32,
}

struct WideCall {
    call: LLVMValueRef,
    packed: Vec<Packed>,
    size: u64,
    align: u32,
}

/// Returns how many calls were routed through a thunk.
pub(super) fn route_wide_calls<'ctx>(module: &Module<'ctx>, function: FunctionValue<'ctx>) -> usize {
    let Some(first) = function
        .get_first_basic_block()
        .and_then(|entry| entry.get_first_instruction())
    else {
        return 0;
    };
    let mut calls = Vec::new();
    for block in function.get_basic_blocks() {
        for instruction in block.get_instructions() {
            if instruction.get_opcode() != InstructionOpcode::Call {
                continue;
            }
            // SAFETY: `instruction` is a live call instruction of `module`.
            if let Some(call) = unsafe { wide_call(module, instruction.as_value_ref()) } {
                calls.push(call);
            }
        }
    }
    if calls.is_empty() {
        return 0;
    }

    let size = calls.iter().map(|call| call.size).max().unwrap_or(0).max(1);
    let align = calls.iter().map(|call| call.align).max().unwrap_or(1);
    // SAFETY: every value below belongs to `function` or `module`, both alive; the builder
    // is disposed before returning.
    unsafe {
        let context = LLVMGetTypeContext(LLVMTypeOf(function.as_value_ref()));
        let builder = LLVMCreateBuilderInContext(context);
        // The arguments of a call are only in the buffer from their stores to the call, so
        // all wide calls of the function share one.
        LLVMPositionBuilderBefore(builder, first.as_value_ref());
        let buffer = LLVMBuildAlloca(
            builder,
            LLVMArrayType2(LLVMInt8TypeInContext(context), size),
            c"".as_ptr(),
        );
        LLVMSetAlignment(buffer, align);

        for wide in &calls {
            let function_type = LLVMGetCalledFunctionType(wide.call);
            let return_type = LLVMGetReturnType(function_type);
            let thunk = build_thunk(module, context, builder, wide, return_type);

            LLVMPositionBuilderBefore(builder, wide.call);
            for packed in &wide.packed {
                let slot = slot_address(context, builder, buffer, packed.offset);
                let value = LLVMGetOperand(wide.call, packed.operand);
                LLVMSetAlignment(LLVMBuildStore(builder, value, slot), packed.align);
            }
            let mut arguments = [buffer];
            let result = LLVMBuildCall2(
                builder,
                thunk_type(context, return_type),
                thunk,
                arguments.as_mut_ptr(),
                1,
                c"".as_ptr(),
            );
            LLVMReplaceAllUsesWith(wide.call, result);
            LLVMInstructionEraseFromParent(wide.call);
        }
        LLVMDisposeBuilder(builder);
    }
    calls.len()
}

/// Delete thunks that nothing calls. They are left behind when a rewritten function is
/// discarded.
pub(super) fn remove_unused_thunks(module: &Module<'_>) {
    let unused = module
        .get_functions()
        .filter(|function| function.get_name().to_bytes().starts_with(THUNK_NAME.to_bytes()))
        // SAFETY: `function` is a live function of `module`.
        .filter(|function| unsafe { LLVMGetFirstUse(function.as_value_ref()) }.is_null())
        .collect::<Vec<_>>();
    for function in unused {
        // SAFETY: the function has no uses and no handle to it is kept.
        unsafe { LLVMDeleteFunction(function.as_value_ref()) };
    }
}

/// Describes `call` when it has to go through a thunk and can.
unsafe fn wide_call(module: &Module<'_>, call: LLVMValueRef) -> Option<WideCall> {
    // SAFETY: the caller passes a live call instruction of `module`.
    unsafe {
        let argument_count = LLVMGetNumArgOperands(call);
        let callee = LLVMGetCalledValue(call);
        if argument_count as usize <= NATIVE_CALL_MAX_ARGS
            || LLVMGetNumOperandBundles(call) != 0
            || LLVMGetTailCallKind(call) == LLVMTailCallKind::LLVMTailCallKindMustTail
            || !LLVMIsAInlineAsm(callee).is_null()
            || LLVMIsFunctionVarArg(LLVMGetCalledFunctionType(call)) != 0
            || value_name(callee).starts_with(b"llvm.")
        {
            return None;
        }
        for name in STACK_BOUND_ATTRIBUTES {
            let kind = LLVMGetEnumAttributeKindForName(name.as_ptr().cast(), name.len());
            for index in 1..=argument_count {
                if !LLVMGetCallSiteEnumAttribute(call, index, kind).is_null()
                    || (!LLVMIsAFunction(callee).is_null()
                        && !LLVMGetEnumAttributeAtIndex(callee, index, kind).is_null())
                {
                    return None;
                }
            }
        }

        // Constants stay operands of the call inside the thunk. The callee is the last
        // operand, and travels through the buffer when it is computed at run time.
        let layout = LLVMGetModuleDataLayout(module.as_mut_ptr());
        let mut wide = WideCall {
            call,
            packed: Vec::new(),
            size: 0,
            align: 1,
        };
        let callee_operand = (LLVMGetNumOperands(call) as u32).checked_sub(1)?;
        for operand in (0..argument_count).chain([callee_operand]) {
            let value = LLVMGetOperand(call, operand);
            if !LLVMIsAConstant(value).is_null() {
                continue;
            }
            let value_type = LLVMTypeOf(value);
            if !matches!(
                LLVMGetTypeKind(value_type),
                LLVMTypeKind::LLVMIntegerTypeKind
                    | LLVMTypeKind::LLVMPointerTypeKind
                    | LLVMTypeKind::LLVMHalfTypeKind
                    | LLVMTypeKind::LLVMFloatTypeKind
                    | LLVMTypeKind::LLVMDoubleTypeKind
            ) {
                return None;
            }
            let align = LLVMABIAlignmentOfType(layout, value_type).max(1);
            let offset = wide.size.next_multiple_of(u64::from(align));
            wide.size = offset.checked_add(LLVMABISizeOfType(layout, value_type))?;
            wide.align = wide.align.max(align);
            wide.packed.push(Packed { operand, offset, align });
        }
        Some(wide)
    }
}

unsafe fn build_thunk(
    module: &Module<'_>,
    context: LLVMContextRef,
    builder: LLVMBuilderRef,
    wide: &WideCall,
    return_type: LLVMTypeRef,
) -> LLVMValueRef {
    // SAFETY: the caller passes a live call of `module` and a builder of the same context.
    unsafe {
        let thunk = LLVMAddFunction(
            module.as_mut_ptr(),
            THUNK_NAME.as_ptr(),
            thunk_type(context, return_type),
        );
        LLVMSetLinkage(thunk, LLVMLinkage::LLVMInternalLinkage);
        // The VM calls the thunk through its address, so there is nothing to inline it into.
        let noinline = LLVMGetEnumAttributeKindForName(c"noinline".as_ptr(), 8);
        LLVMAddAttributeAtIndex(thunk, u32::MAX, LLVMCreateEnumAttribute(context, noinline, 0));

        LLVMPositionBuilderAtEnd(builder, LLVMAppendBasicBlockInContext(context, thunk, c"".as_ptr()));
        let buffer = LLVMGetParam(thunk, 0);
        let call = LLVMInstructionClone(wide.call);
        for packed in &wide.packed {
            let slot = slot_address(context, builder, buffer, packed.offset);
            let value_type = LLVMTypeOf(LLVMGetOperand(wide.call, packed.operand));
            let value = LLVMBuildLoad2(builder, value_type, slot, c"".as_ptr());
            LLVMSetAlignment(value, packed.align);
            LLVMSetOperand(call, packed.operand, value);
        }
        // The location belongs to the caller's subprogram.
        LLVMInstructionSetDebugLoc(call, std::ptr::null_mut());
        LLVMInsertIntoBuilderWithName(builder, call, c"".as_ptr());
        if LLVMGetTypeKind(return_type) == LLVMTypeKind::LLVMVoidTypeKind {
            LLVMBuildRetVoid(builder);
        } else {
            LLVMBuildRet(builder, call);
        }
        thunk
    }
}

unsafe fn thunk_type(context: LLVMContextRef, return_type: LLVMTypeRef) -> LLVMTypeRef {
    // SAFETY: the caller passes a live context and a type that belongs to it.
    unsafe {
        let mut parameters = [LLVMPointerTypeInContext(context, 0)];
        LLVMFunctionType(return_type, parameters.as_mut_ptr(), 1, 0)
    }
}

unsafe fn slot_address(
    context: LLVMContextRef,
    builder: LLVMBuilderRef,
    buffer: LLVMValueRef,
    offset: u64,
) -> LLVMValueRef {
    if offset == 0 {
        return buffer;
    }
    // SAFETY: the caller passes a positioned builder and a pointer value of `context`.
    unsafe {
        let mut index = [LLVMConstInt(LLVMInt64TypeInContext(context), offset, 0)];
        LLVMBuildInBoundsGEP2(
            builder,
            LLVMInt8TypeInContext(context),
            buffer,
            index.as_mut_ptr(),
            1,
            c"".as_ptr(),
        )
    }
}

unsafe fn value_name<'a>(value: LLVMValueRef) -> &'a [u8] {
    // SAFETY: the caller passes a live value; LLVM owns the name for as long as it lives.
    unsafe {
        let mut length = 0;
        let name = LLVMGetValueName2(value, &mut length);
        if name.is_null() {
            return &[];
        }
        std::slice::from_raw_parts(name.cast::<u8>(), length)
    }
}
