//! Merge the static allocas of an entry block into one frame alloca.
//!
//! The translator keeps every value that is used outside its defining block in a VM register
//! for the whole function. Unoptimized IR keeps each local in an alloca of its own, so a
//! function with about thirty locals has no register left before its body is lowered. After
//! this rewrite the frame is the only such value: each use computes its slot address right
//! in front of it, as a block-local temporary.
//!
//! Lifetime markers of merged allocas are dropped, because they only accept an alloca. That
//! can only extend the life of a slot.

use amice_plugin::inkwell::llvm_sys::core::{
    LLVMBuildAlloca, LLVMBuildInBoundsGEP2, LLVMConstInt, LLVMConstIntGetZExtValue, LLVMCountIncoming,
    LLVMCreateBuilderInContext, LLVMDisposeBuilder, LLVMGetAlignment, LLVMGetAllocatedType,
    LLVMGetBasicBlockTerminator, LLVMGetCalledValue, LLVMGetFirstUse, LLVMGetIncomingBlock, LLVMGetIncomingValue,
    LLVMGetNextUse, LLVMGetNumOperands, LLVMGetOperand, LLVMGetPointerAddressSpace, LLVMGetTypeContext, LLVMGetUser,
    LLVMGetValueName2, LLVMInstructionEraseFromParent, LLVMInt8TypeInContext, LLVMInt64TypeInContext, LLVMIsACallInst,
    LLVMIsACatchPadInst, LLVMIsAConstantInt, LLVMIsAInstruction, LLVMIsAPHINode, LLVMPositionBuilderBefore,
    LLVMSetAlignment, LLVMSetOperand, LLVMTypeIsSized, LLVMTypeOf,
};
use amice_plugin::inkwell::llvm_sys::prelude::{LLVMBasicBlockRef, LLVMBuilderRef, LLVMValueRef};
use amice_plugin::inkwell::llvm_sys::target::{LLVMABISizeOfType, LLVMGetModuleDataLayout};
use amice_plugin::inkwell::module::Module;
use amice_plugin::inkwell::types::AsTypeRef;
use amice_plugin::inkwell::values::{AnyValue, AsValueRef, FunctionValue, InstructionOpcode};
use anyhow::{Context, bail};

struct Slot {
    alloca: LLVMValueRef,
    size: u64,
    align: u32,
    offset: u64,
    users: Vec<LLVMValueRef>,
}

/// Returns how many allocas were merged. Zero means the function was left untouched.
pub(super) fn merge_static_allocas<'ctx>(
    module: &Module<'ctx>,
    function: FunctionValue<'ctx>,
) -> anyhow::Result<usize> {
    let Some(entry) = function.get_first_basic_block() else {
        return Ok(0);
    };
    let Some(first) = entry.get_first_instruction() else {
        return Ok(0);
    };

    // Everything below is checked before the first change: a slot is either moved with all of
    // its uses or stays an alloca.
    let mut slots = Vec::new();
    let mut next = Some(first);
    while let Some(instruction) = next {
        next = instruction.get_next_instruction();
        if instruction.get_opcode() != InstructionOpcode::Alloca {
            continue;
        }
        // The C API has no query for these two flags.
        let text = instruction.print_to_string().to_string();
        if text.contains(" swifterror") || text.contains(" inalloca ") {
            continue;
        }
        // SAFETY: `instruction` is a live alloca of `module`.
        if let Some(slot) = unsafe { slot_for(module, instruction.as_value_ref()) } {
            slots.push(slot);
        }
    }
    if slots.len() < 2 {
        return Ok(0);
    }

    // Largest alignment first, so that no padding is needed between slots.
    slots.sort_by(|a, b| b.align.cmp(&a.align));
    let mut frame_size = 0u64;
    for slot in &mut slots {
        frame_size = frame_size.next_multiple_of(u64::from(slot.align));
        slot.offset = frame_size;
        frame_size = frame_size
            .checked_add(slot.size)
            .context("alloca frame size overflow")?;
    }
    let frame_align = slots[0].align;
    let frame_len = u32::try_from(frame_size.max(1)).context("alloca frame is too large")?;

    let context = module.get_context();
    // SAFETY: all values below belong to `function`, which is alive, and the builder is
    // disposed before returning.
    unsafe {
        let context_ref = LLVMGetTypeContext(LLVMTypeOf(function.as_value_ref()));
        let builder = LLVMCreateBuilderInContext(context_ref);
        let byte = LLVMInt8TypeInContext(context_ref);
        let offset_type = LLVMInt64TypeInContext(context_ref);
        LLVMPositionBuilderBefore(builder, first.as_value_ref());
        let frame = LLVMBuildAlloca(
            builder,
            context.i8_type().array_type(frame_len).as_type_ref(),
            c"".as_ptr(),
        );
        LLVMSetAlignment(frame, frame_align);

        let address = |builder: LLVMBuilderRef, before: LLVMValueRef, offset: u64| {
            if offset == 0 {
                return frame;
            }
            LLVMPositionBuilderBefore(builder, before);
            let mut index = [LLVMConstInt(offset_type, offset, 0)];
            LLVMBuildInBoundsGEP2(builder, byte, frame, index.as_mut_ptr(), 1, c"".as_ptr())
        };
        let mut lifetime_markers = Vec::new();
        for slot in &slots {
            for &user in &slot.users {
                if is_lifetime_marker(user) {
                    lifetime_markers.push(user);
                } else if !LLVMIsAPHINode(user).is_null() {
                    // A phi reads its operand on the edge: compute the address at the end of
                    // the incoming block, once per block.
                    let mut computed: Vec<(LLVMBasicBlockRef, LLVMValueRef)> = Vec::new();
                    for index in 0..LLVMCountIncoming(user) {
                        if LLVMGetIncomingValue(user, index) != slot.alloca {
                            continue;
                        }
                        let block = LLVMGetIncomingBlock(user, index);
                        let value = match computed.iter().find(|(seen, _)| *seen == block) {
                            Some((_, value)) => *value,
                            None => {
                                let value = address(builder, LLVMGetBasicBlockTerminator(block), slot.offset);
                                computed.push((block, value));
                                value
                            },
                        };
                        LLVMSetOperand(user, index, value);
                    }
                } else {
                    let value = address(builder, user, slot.offset);
                    for index in 0..LLVMGetNumOperands(user) {
                        if LLVMGetOperand(user, index as u32) == slot.alloca {
                            LLVMSetOperand(user, index as u32, value);
                        }
                    }
                }
            }
        }
        LLVMDisposeBuilder(builder);

        for marker in lifetime_markers {
            LLVMInstructionEraseFromParent(marker);
        }
        for slot in &slots {
            if !LLVMGetFirstUse(slot.alloca).is_null() {
                bail!("merged alloca still has uses");
            }
            LLVMInstructionEraseFromParent(slot.alloca);
        }
    }
    Ok(slots.len())
}

/// The layout and users of a static alloca, or `None` when it has to stay as it is.
unsafe fn slot_for(module: &Module<'_>, alloca: LLVMValueRef) -> Option<Slot> {
    // SAFETY: the caller passes a live alloca instruction of `module`.
    unsafe {
        let allocated = LLVMGetAllocatedType(alloca);
        let count = LLVMGetOperand(alloca, 0);
        if LLVMTypeIsSized(allocated) == 0
            || LLVMIsAConstantInt(count).is_null()
            || LLVMGetPointerAddressSpace(LLVMTypeOf(alloca)) != 0
        {
            return None;
        }
        let element = LLVMABISizeOfType(LLVMGetModuleDataLayout(module.as_mut_ptr()), allocated);
        let size = element.checked_mul(LLVMConstIntGetZExtValue(count))?;

        let mut users = Vec::new();
        let mut use_ref = LLVMGetFirstUse(alloca);
        while !use_ref.is_null() {
            let user = LLVMGetUser(use_ref);
            // A catchpad names its alloca directly, and so do the intrinsics below.
            if LLVMIsAInstruction(user).is_null()
                || !LLVMIsACatchPadInst(user).is_null()
                || called_name(user)
                    .is_some_and(|name| name.starts_with("llvm.localescape") || name.starts_with("llvm.gcroot"))
            {
                return None;
            }
            if !users.contains(&user) {
                users.push(user);
            }
            use_ref = LLVMGetNextUse(use_ref);
        }
        Some(Slot {
            alloca,
            size,
            align: LLVMGetAlignment(alloca).max(1),
            offset: 0,
            users,
        })
    }
}

unsafe fn is_lifetime_marker(user: LLVMValueRef) -> bool {
    // SAFETY: the caller passes a live instruction.
    unsafe { called_name(user) }.is_some_and(|name| name.starts_with("llvm.lifetime."))
}

unsafe fn called_name(user: LLVMValueRef) -> Option<String> {
    // SAFETY: the caller passes a live instruction; the name bytes are copied before returning.
    unsafe {
        if LLVMIsACallInst(user).is_null() {
            return None;
        }
        let mut length = 0;
        let name = LLVMGetValueName2(LLVMGetCalledValue(user), &mut length);
        if name.is_null() {
            return None;
        }
        Some(String::from_utf8_lossy(std::slice::from_raw_parts(name.cast::<u8>(), length)).into_owned())
    }
}
