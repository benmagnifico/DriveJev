"""Extract the WaymoQA image-question frames from WOD-E2E test shards.

    grep -v "^#" eval/waymoqa/shards.txt | sed "s#^#gs://waymo_open_dataset_end_to_end_camera_v_1_0_0/#" \
        | gsutil -m cp -I data/wod_e2e_test/
    python -m eval.waymoqa.frames --ann data/waymoqa/test.jsonl --shards data/wod_e2e_test --out data/waymoqa/frames

Downloading the shards needs your own Waymo Open Dataset licence (sign in at waymo.com/open and
accept the terms, then authenticate gsutil). The 265 frames of the image questions sit in the 170
test shards listed in shards.txt (about 300 GB); the frames of one segment are spread over many
shards. A shard can be deleted once it is processed (--delete-shards). Processed shards are recorded
in <out>/done_shards.txt, so the command can be resumed.

For every frame that an image question refers to, the eight camera JPEGs are decoded, undistorted
with the camera intrinsics (cv2.undistort, new camera matrix from getOptimalNewCameraMatrix with
alpha 0) and stored as JPEG quality 95, as the authors' dataset/extract_for_imageqa.py does.
Frames are written as <token>_<frame index, 3 digits>_<CAMERA>.jpg.

The reader needs neither TensorFlow nor the waymo-open-dataset package: it parses the TFRecord
framing and the few protobuf fields it needs (frame name, camera calibrations, camera images).
"""
from __future__ import annotations

import argparse
import glob
import os
import struct

import numpy as np

from eval.waymoqa.data import CAMERAS, annotations

CAMERA_NAME = {0: "UNKNOWN", 1: "FRONT", 2: "FRONT_LEFT", 3: "FRONT_RIGHT", 4: "SIDE_LEFT", 5: "SIDE_RIGHT",
               6: "REAR_LEFT", 7: "REAR", 8: "REAR_RIGHT"}

# ---------------------------------------------------------------------------------------- TFRecord and protobuf
_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0x82F63B78 if _c & 1 else _c >> 1
    _TABLE.append(_c)


def _masked_crc(data):
    crc = 0xFFFFFFFF
    for b in data:
        crc = _TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def iter_tfrecord(path):
    """Payloads of a TFRecord file; the length checksum of every record is verified."""
    with open(path, "rb") as f:
        while True:
            hdr = f.read(8)
            if not hdr:
                return
            (n,) = struct.unpack("<Q", hdr)
            (crc,) = struct.unpack("<I", f.read(4))
            if crc != _masked_crc(hdr):
                raise IOError(f"length checksum mismatch in {path}")
            data = f.read(n)
            f.read(4)
            if len(data) != n:
                raise IOError(f"truncated record in {path}")
            yield data


def _varint(buf, i):
    shift = res = 0
    while True:
        b = buf[i]
        i += 1
        res |= (b & 0x7F) << shift
        if not b & 0x80:
            return res, i
        shift += 7


def _fields(buf):
    """(field number, wire type, value) of one protobuf message."""
    buf = memoryview(buf)
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v, i = buf[i:i + 8], i + 8
        elif wt == 2:
            ln, i = _varint(buf, i)
            v, i = buf[i:i + ln], i + ln
        elif wt == 5:
            v, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
        yield fn, wt, v


def _doubles(wt, v):
    if wt == 2:
        return np.frombuffer(bytes(v), dtype="<f8").tolist()
    return [struct.unpack("<d", bytes(v))[0]]


def frame_name(record):
    """E2EDFrame.frame.context.name, '<token>-<frame index>'."""
    for fn, _, v in _fields(record):
        if fn == 1:
            for f2, _, v2 in _fields(v):
                if f2 == 1:
                    for f3, _, v3 in _fields(v2):
                        if f3 == 1:
                            return bytes(v3).decode()
    return None


def decode_frame(record):
    """{camera: jpeg bytes}, {camera: intrinsic [f_u, f_v, c_u, c_v, k1, k2, p1, p2, k3]} of one E2EDFrame."""
    images, intrinsics = {}, {}
    for fn, _, v in _fields(record):
        if fn != 1:
            continue
        for f2, _, v2 in _fields(v):
            if f2 == 1:                                           # Context
                for f3, _, v3 in _fields(v2):
                    if f3 == 2:                                   # CameraCalibration
                        name, intr = None, []
                        for f4, w4, v4 in _fields(v3):
                            if f4 == 1:
                                name = CAMERA_NAME.get(v4, str(v4))
                            elif f4 == 2:
                                intr += _doubles(w4, v4)
                        intrinsics[name] = intr
            elif f2 == 4:                                         # CameraImage
                name, jpeg = None, None
                for f3, _, v3 in _fields(v2):
                    if f3 == 1:
                        name = CAMERA_NAME.get(v3, str(v3))
                    elif f3 == 2:
                        jpeg = bytes(v3)
                images[name] = jpeg
    return images, intrinsics


# ---------------------------------------------------------------------------------------- image export
def official_jpeg(jpeg, intrinsic, quality=95):
    """Decode, undistort with the camera intrinsics and encode as JPEG, as the WaymoQA image export."""
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    intr = np.asarray(intrinsic or [], dtype=np.float32)
    if intr.size >= 9:
        fu, fv, cu, cv_ = intr[:4]
        K = np.array([[fu, 0, cu], [0, fv, cv_], [0, 0, 1]], dtype=np.float32)
        D = np.array(intr[4:9], dtype=np.float32)
        h, w = img.shape[:2]
        new_k, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=0)
        img = cv2.undistort(img, K, D, None, new_k)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def extract_shard(path, wanted, out_dir):
    """Write the frames of `wanted` ({'<token>-<NNN>'}) found in one shard; returns the names written."""
    written = []
    for record in iter_tfrecord(path):
        name = frame_name(record)
        if name not in wanted:
            continue
        images, intrinsics = decode_frame(record)
        if any(cam not in images for cam in CAMERAS):
            continue                                              # the authors' export skips incomplete frames too
        token, idx = name.rsplit("-", 1)
        for cam in CAMERAS:
            dst = os.path.join(out_dir, f"{token}_{int(idx):03d}_{cam}.jpg")
            with open(dst + ".part", "wb") as f:
                f.write(official_jpeg(images[cam], intrinsics.get(cam)))
            os.replace(dst + ".part", dst)
        written.append(name)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="WaymoQA test.jsonl")
    ap.add_argument("--shards", required=True, nargs="+", help="WOD-E2E test shard files or folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--delete-shards", action="store_true")
    a = ap.parse_args()
    import cv2
    cv2.setNumThreads(4)
    os.makedirs(a.out, exist_ok=True)
    wanted = {f"{r['token']}-{int(r['frame_index']):03d}" for _, r in annotations(a.ann) if r["type"] == "image"}
    shards = []
    for s in a.shards:
        shards += sorted(glob.glob(os.path.join(s, "*.tfrecord-*"))) if os.path.isdir(s) else [s]
    done_file = os.path.join(a.out, "done_shards.txt")
    done = set(open(done_file).read().split()) if os.path.exists(done_file) else set()
    for k, shard in enumerate(shards):
        if os.path.basename(shard) in done:
            continue
        got = extract_shard(shard, wanted, a.out)
        with open(done_file, "a") as f:
            f.write(os.path.basename(shard) + "\n")
        if a.delete_shards:
            os.remove(shard)
        print(f"[{k + 1}/{len(shards)}] {os.path.basename(shard)}: {len(got)} frames", flush=True)
    have = {n for n in wanted
            if all(os.path.exists(os.path.join(a.out, f"{n.rsplit('-', 1)[0]}_{int(n.rsplit('-', 1)[1]):03d}_{c}.jpg"))
                   for c in CAMERAS)}
    print(f"{len(have)} of {len(wanted)} question frames present in {a.out}")


if __name__ == "__main__":
    main()
