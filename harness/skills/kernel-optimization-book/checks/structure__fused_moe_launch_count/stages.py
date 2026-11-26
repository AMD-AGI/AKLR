"""The launches of p4A (two) and p4B (three) as separate calls, on buffers set up once: each closure issues one
launch exactly as the kernel's ``run`` issues it, so a stage can be timed alone on the same ruler. The stream is read at
each call, as ``run`` reads it: the ruler captures the call on a stream of its own."""
import torch


def p4a_stages(mod, call):
    """{'stage1': ..., 'stage2': ...}: p4A's two launches (stage 1 carries the sort, quantization and zeroing)."""
    hs, out = call["hidden_states"], call["out"]
    n_tokens = hs.shape[0]
    stage1, stage2, grid1, n_blocks2, ws_bytes, offsets = mod._fold_plan(n_tokens)
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=hs.device)
    base = ws.data_ptr()
    sids, swts, seids, nvalid, inter, iscale = (base + o for o in offsets)
    def s1():
        stream = torch.cuda.current_stream(hs.device).cuda_stream
        mod._launch(stage1, call["topk_ids"].data_ptr(), call["topk_weights"].data_ptr(), out.data_ptr(),
                    call["w1"].data_ptr(), call["w1_scale"].data_ptr(), hs.data_ptr(), n_tokens, seids, nvalid,
                    inter, iscale, sids, swts, grid1, stream)

    def s2():
        stream = torch.cuda.current_stream(hs.device).cuda_stream
        mod._launch(stage2, inter, iscale, call["w2"].data_ptr(), call["w2_scale"].data_ptr(), seids, nvalid,
                    sids, swts, n_tokens, out.data_ptr(), n_blocks2, stream)

    s1(); s2(); torch.cuda.synchronize()
    return {"stage1": s1, "stage2": s2, "_keep": ws}


def p4b_stages(mod, call):
    """{'prologue': ..., 'stage1': ..., 'stage2': ...}: p4B's three launches."""
    hs, out = call["hidden_states"], call["out"]
    n_tokens = hs.shape[0]
    dev = hs.device
    launch_sort, stage1, stage2, p = mod._plan(n_tokens, dev.index)
    i32, u8, f32 = torch.int32, torch.uint8, torch.float32
    INTER, MODEL = mod.INTER_DIM, mod.MODEL_DIM
    b = dict(
        a2=torch.empty((p["sorted_rows"], INTER // 2), dtype=u8, device=dev),
        a2_scale=torch.empty(p["a2_scale_rows"] * (INTER // 32), dtype=u8, device=dev),
        sorted_ids=torch.empty(p["sorted_rows"], dtype=i32, device=dev),
        sorted_weights=torch.empty(p["sorted_rows"], dtype=f32, device=dev),
        sorted_expert_ids=torch.empty(p["n_blocks"], dtype=i32, device=dev),
        num_valid_ids=torch.empty(2, dtype=i32, device=dev),
        a1=torch.empty((n_tokens, MODEL // 2), dtype=u8, device=dev),
        a1_scale=torch.empty((p["sorted_rows"], MODEL // 32), dtype=u8, device=dev),
        empty_f32=torch.empty(0, dtype=f32, device=dev),
    )
    pa = mod.ptr_arg

    def pro():
        stream = torch.cuda.current_stream(dev)
        mod._run_compiled(launch_sort, call["topk_ids"], call["topk_weights"], b["sorted_ids"], b["sorted_weights"],
                          b["sorted_expert_ids"], b["num_valid_ids"], out.view(i32), n_tokens, p["moe_buf_elems"],
                          hs, b["a1"].view(-1), b["a1_scale"].view(-1), p["sort_grid"], mod.fx.Stream(stream))

    def s1():
        stream = torch.cuda.current_stream(dev)
        mod._run_compiled(stage1, pa(b["a2"].view(-1)), pa(b["a1"].view(-1)), pa(call["w1"].view(-1)),
                          pa(b["a1_scale"].view(-1)), pa(call["w1_scale"].view(-1)), pa(b["sorted_ids"]),
                          pa(b["sorted_expert_ids"]), pa(b["empty_f32"]), pa(b["num_valid_ids"]), pa(b["empty_f32"]),
                          pa(b["a2_scale"]), n_tokens, 2 * INTER, MODEL, p["stage1_grid_y"], 1.0, 1.0, 1.0, 1.0,
                          float("inf"), stream)

    def s2():
        stream = torch.cuda.current_stream(dev)
        mod._run_compiled(stage2, b["a2"].data_ptr(), b["a2_scale"].data_ptr(), call["w2"].data_ptr(),
                          call["w2_scale"].data_ptr(), b["sorted_expert_ids"].data_ptr(),
                          b["num_valid_ids"].data_ptr(), b["sorted_ids"].data_ptr(),
                          b["sorted_weights"].data_ptr(), out.data_ptr(), n_tokens, p["n_blocks"], p["stage2_grid"],
                          INTER, MODEL, out.data_ptr(), out.data_ptr(), stream)

    pro(); s1(); s2(); torch.cuda.synchronize()
    return {"prologue": pro, "stage1": s1, "stage2": s2, "_keep": b}
