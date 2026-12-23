# Software-in-the-loop flights (ArduPilot ArduPlane SITL)

1. Build the SITL flight stack (ArduPilot branch Plane-4.5, commit 5ddc3da):
   git clone --depth 1 -b Plane-4.5 https://github.com/ArduPilot/ardupilot.git
   cd ardupilot && git submodule update --init --depth 1 modules/waf modules/mavlink modules/DroneCAN/DSDL \
       modules/DroneCAN/pydronecan modules/DroneCAN/dronecan_dsdlc modules/DroneCAN/libcanard
   pip install "empy==3.3.4" pexpect future pymavlink dronecan
   ./waf configure --board sitl && ./waf plane
2. Point the environment variable ARDUPILOT_HOME to the ArduPilot folder (default ~/ardupilot).
3. Run the missions on two SITL instances (instance index selects the MAVLink port 5760+10*inst):
   python sitl_loop.py --inst 0 --speedup 15 --jobs jobs0.json --out sitl_res0.json --log mcc:80000,ccmpc:80000,soft10:80000,ce1:80000
   python sitl_loop.py --inst 1 --speedup 15 --jobs jobs1.json --out sitl_res1.json
   python sitl_loop.py --inst 0 --speedup 15 --jobs jobs2.json --out sitl_res2.json
   python sitl_loop.py --inst 1 --speedup 15 --jobs jobs3.json --out sitl_res3.json
   python sitl_loop.py --inst 0 --speedup 15 --jobs jobs4.json --out sitl_res4.json
   python sitl_loop.py --inst 1 --speedup 15 --jobs jobs5.json --out sitl_res5.json
   The job lists contain [name, planner configuration, seed]; seeds 80000-80099 for JCC-AIF and 80000-80039 for
   the baselines; jobs4.json and jobs5.json hold the best-tuned Soft-AIF (lambda = 50) and CE-CZ (2 km).
4. figures/fig_eng.py draws Fig. 6 from results/sitl/sitl_res*.json and the logged missions.
