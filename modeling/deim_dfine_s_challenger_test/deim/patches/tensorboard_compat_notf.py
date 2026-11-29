# tensorboard's documented opt-out of the tensorflow import: an empty module at tensorboard/compat/notf.py makes
# tensorboard use its own numpy-based backend. Needed when the base environment carries a tensorflow built for numpy 1.x
# (tensorboard imports it and crashes). Copy this file to <env>/Lib/site-packages/tensorboard/compat/notf.py.
