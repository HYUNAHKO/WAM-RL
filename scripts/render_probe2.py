import faulthandler, sys, time; faulthandler.dump_traceback_later(60, exit=True)
t=time.time(); print("import", flush=True)
import sapien; print("imported", time.time()-t, flush=True)
d = sapien.render.RenderDevice if hasattr(sapien.render,'RenderDevice') else None
try:
    print([str(x) for x in sapien.render.get_device_summary().splitlines()][:10], flush=True)
except Exception as e: print("summary err", e, flush=True)
sc = sapien.Scene(); print("scene ok", time.time()-t, flush=True)
