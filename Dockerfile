# TCAFF (ICRA 2025): temporally consistent robot frame alignment. CPU only, headless.
#
#   docker build -t tcaff:demo .
#
# Short demo on simulated data, no download (install check, the unmodified demo/demo.py, a small
# comparison with single CLIPPER solutions):
#   docker run --rm tcaff:demo
# Full comparison (all simulated criteria), about 1 h:
#   docker run --rm -e FULL=1 tcaff:demo
#
# The TCAFF MOT data set (Google Form in the README), mounted read-only:
#   docker run --rm -v <data set>:/data:ro -v "$PWD/out:/out" -e TCAFF_MOT_DATASET=/data tcaff:demo \
#       python3 demo/demo.py --params demo/params/tcaff_mot_dataset.yaml --output /out/tcaff_mot_dataset.png
#
# Two real robots of the open Kimera-Multi subset of the ROMAN demo (4.5 GB with the weights):
#   bash docker/fetch_kimera_subset.sh <data>
#   docker run --rm -v <data>:/data:ro -v "$PWD/out:/out" tcaff:demo docker/run_kimera.sh
#
# A mounted /out must be writable by uid 1000 (mkdir -p out && chmod 777 out).
# CLIPPER's CMakeLists.txt compiles with -march=native: build the image on the computer that runs
# it. An image from a newer CPU can stop with "Illegal instruction" on an older one.

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    OMP_NUM_THREADS=2 \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl \
        libeigen3-dev libblas-dev liblapack-dev \
        python3 python3-dev python3-pip \
        libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install "numpy==1.26.4" "torch==2.1.2" "torchvision==0.16.2" \
        --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

# SciPy below 1.15: demo.py passes a NaN matrix to Rotation.from_matrix while there is no alignment,
# and SciPy 1.15.3 raises an error there
RUN python3 -m pip install "scipy==1.13.1" "matplotlib==3.8.4" "pyyaml==6.0.2" \
        "opencv-python-headless==4.10.0.84" "tqdm==4.66.5" "scikit-image==0.24.0" \
        "pandas==2.2.2" "motmetrics==1.4.0" "rosbags==0.10.4" "pykitti==0.3.1" "evo==1.29.0"

# FastSAM and YOLOv7 are imported by demo/detections.py even when stored detections are used
RUN python3 -m pip install "numpy==1.26.4" "ultralytics==8.0.120" "opencv-python==4.10.0.84" \
        "requests" "wget" "seaborn" "ftfy" "regex" "setuptools==69.5.1" \
    && python3 -m pip install --no-deps "yolov7-package==0.0.13" \
        "git+https://github.com/CASIA-IVA-Lab/FastSAM@4d153e909f0ad9c8ecd7632566e5a24e21cf0071" \
        "git+https://github.com/openai/CLIP.git@a1d071733d7111c9c014f024669f959182114e33" \
    && python3 -m pip uninstall -y opencv-python \
    && python3 -m pip install --force-reinstall --no-deps "opencv-python-headless==4.10.0.84"

# setup.py names FastSAM and these two with git+ssh:// (needs a GitHub key); same commits, https
RUN python3 -m pip install --no-deps \
        "git+https://github.com/mbpeterson70/robotdatapy@0e7853d63b424ea4b074eb6e203d82ad5a9ecf5c" \
        "git+https://github.com/mbpeterson70/plot_utils@fab133e1c187174062abd2799d727a75cb826021"

# CLIPPER (README step), pinned; needs BLAS/LAPACK for the SCS solver that it fetches
ARG JOBS=2
RUN git clone https://github.com/mit-acl/clipper.git /opt/clipper \
    && cd /opt/clipper && git checkout -q e514dc2 \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 \
    && cmake --build build -j${JOBS} \
    && cmake --build build --target pip-install -j${JOBS} \
    && python3 -c "import clipperpy; print('clipperpy', clipperpy.__version__)"

COPY setup.py README.md LICENSE /tcaff/
COPY tcaff /tcaff/tcaff
COPY demo /tcaff/demo
RUN python3 -m pip install --no-deps /tcaff

COPY docker /tcaff/docker
RUN chmod +x /tcaff/docker/*.sh && useradd -m -u 1000 demo && mkdir -p /out && chown demo /out
WORKDIR /tcaff
USER demo
CMD ["/tcaff/docker/run_demo.sh"]
