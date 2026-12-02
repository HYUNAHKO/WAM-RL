import sapien, traceback
try:
    sc = sapien.Scene()
    cam = sc.add_camera("c", 64, 48, 1.0, 0.01, 10)
    sc.update_render(); cam.take_picture(); print("RENDER_OK", cam.get_picture("Color").shape)
    sapien.render.set_camera_shader_dir("rt"); print("rt ok")
except Exception: traceback.print_exc()
