import os.path as osp
import sys

def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)

this_dir = osp.dirname(__file__)

# Add lib to PYTHONPATH
lib_path = osp.join(this_dir, 'lib')
add_path(lib_path)

# Add project-local DCNv2 before site-packages entries from other MOT projects.
dcn_path = osp.join(this_dir, '..', 'DCNv2')
add_path(dcn_path)
