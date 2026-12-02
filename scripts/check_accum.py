import torch
from accelerate import Accelerator
acc = Accelerator(gradient_accumulation_steps=8, mixed_precision="bf16", step_scheduler_with_optimizer=False)
m = torch.nn.Linear(4, 4).to(torch.bfloat16)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
dl = torch.utils.data.DataLoader(torch.randn(160, 4), batch_size=2)
m, opt, dl = acc.prepare(m, opt, dl)
gs = 0; flags = []
for i, x in enumerate(dl):
    with acc.accumulate(m):
        loss = m(x.to(torch.bfloat16)).float().pow(2).mean()
        acc.backward(loss)
        if acc.sync_gradients:
            opt.step(); opt.zero_grad(); gs += 1
        flags.append(int(acc.sync_gradients))
print("micro_steps", i + 1, "global_steps", gs, "sync pattern", flags[:16])
print("ds grad_accum", acc.state.deepspeed_plugin.deepspeed_config.get("gradient_accumulation_steps"))
