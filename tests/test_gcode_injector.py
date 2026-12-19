from __future__ import annotations

import json
import re
from pathlib import Path
from http.server import ThreadingHTTPServer
import threading

import pytest
from jsonschema import Draft202012Validator

from ai4d.gcode_injector import SafetyLimitExceededError, inject_magnetization
from ai4d.slicer import SliceProfile, SlicerNotFoundError, slice_stl_to_gcode
from web import app


def field(regions):
    return {"bed_transform": {"translate_xy_mm": [0, 0], "rotate_z_deg": 0, "scale": 1}, "regions": regions,
            "compensation": {"spatial_offset_mm": 0, "temporal_offset_ms": 0},
            "safety_limits": {"max_intensity": 1, "max_pulse_ms": 150, "max_duty_cycle": .5}}


def region(extruder="T0", polarity=1, polygon=None, **kwargs):
    return {"id": f"{extruder}_{polarity}", "extruder": extruder,
            "polygon_xy_mm": polygon or [[2, -1], [8, -1], [8, 1], [2, 1]],
            "z_min_mm": 0, "z_max_mm": 1, "polarity": polarity, "intensity": .6,
            "pulse_ms": 40, "active_layers": "all", **kwargs}


def parse_e(lines):
    values=[]
    for line in lines:
        match=re.search(r"\bE(-?\d+(?:\.\d+)?)",line)
        if match and line.startswith("G1"): values.append(float(match.group(1)))
    return values


def test_g90_g91_m82_m83_g92_state_tracking_and_e_conservation(tmp_path):
    src=tmp_path/"in.gcode"; out=tmp_path/"out.gcode"
    src.write_text("G90\nM82\nG92 E0\nG1 X0 Y0 Z0.2 E0 F600\nG1 X10 Y0 E10\nG91\nM83\nG1 X1 E1\nG92 E0\nG1 X1 E1\n")
    result=inject_magnetization(src,field([region()]),out)
    text=out.read_text()
    assert text.startswith("G90\nM82\n")
    assert "G1 X10.00000 Y0.00000 Z0.20000 E10.000000" in text
    assert "G91" not in text and "M83" not in text
    assert "G1 X12.00000 Y0.00000 Z0.20000 E1.000000" in text
    assert "G92 X11.00000 Y0.00000 Z0.20000 E0.000000" in text
    assert result.preview["statistics"]["magnetized_segment_count"] > 0


@pytest.mark.parametrize(("tool","polarity"),[("T0",1),("T0",-1),("T1",1),("T1",-1),("T0",0),("T1",0)])
def test_both_tools_polarity_matching(tmp_path,tool,polarity):
    src=tmp_path/"in.gcode";out=tmp_path/"out.gcode"
    src.write_text(f"G90\nM82\nG1 X0 Y0 Z0.2 E0 F600\n{tool}\nG1 X10 Y0 E10 F600\n")
    regs=[region("T0",1),region("T1",-1)]
    if polarity==0: regs=[]
    else: regs=[region(tool,polarity)]
    inject_magnetization(src,field(regs),out)
    text=out.read_text()
    assert (f"MAG_SET POLARITY={polarity:+d}" in text) if polarity else "MAG_SET" not in text
    assert text.rstrip().endswith("MAG_OFF") if polarity else "MAG_OFF" not in text


def test_crossing_splits_line_and_conserves_absolute_e(tmp_path):
    src=tmp_path/"in.gcode";out=tmp_path/"out.gcode"
    src.write_text("G90\nM82\nG1 X0 Y0 Z0.2 E0 F600\nG1 X10 Y0 E5 F600\n")
    inject_magnetization(src,field([region(polygon=[[2,-1],[8,-1],[8,1],[2,1]])]),out)
    moves=[line for line in out.read_text().splitlines() if line.startswith("G1") and "E" in line and "; travel" not in line]
    assert len(moves)==3
    emitted_e=[float(re.search(r" E(-?[\d.]+)",line).group(1)) for line in moves]
    assert emitted_e[-1] == pytest.approx(5, abs=1e-8)


def test_both_tools_keep_independent_absolute_extrusion_and_layer_states(tmp_path):
    src=tmp_path/"tools.gcode";out=tmp_path/"out.gcode"
    src.write_text("G90\nM82\nG92 E0\nG1 X0 Y0 Z0.2 E0 F600\nG1 X10 Y0 E10\nT1\nG92 E0\nG1 X20 Y0 E0 F600\nG1 X30 Y0 E5\nT0\nG92 E0\nG1 X40 Y0 E0 F600\nG1 X50 Y0 E2\n")
    data=field([region("T0",1),region("T1",-1,[[22,-1],[28,-1],[28,1],[22,1]])])
    result=inject_magnetization(src,data,out)
    text=out.read_text()
    assert "T1" in text and "MAG_SET POLARITY=+1" in text and "MAG_SET POLARITY=-1" in text
    emitted={"T0":[],"T1":[]};tool="T0"
    for line in text.splitlines():
        if line in emitted: tool=line
        elif line.startswith("G92") and re.search(r"\bE-?[\d.]+",line): emitted[tool]=[]
        elif line.startswith("G1") and re.search(r"\bE-?[\d.]+",line) and "; travel" not in line: emitted[tool].append(float(re.search(r"\bE(-?[\d.]+)",line).group(1)))
    for values in emitted.values():
        assert all(b-a >= -1e-6 for a,b in zip(values,values[1:])) or len(values)<2
    assert result.safety_report["passed"]
    t1_text = text.split("T1\n", 1)[1].split("T0\n", 1)[0]
    t1_moves = [line for line in t1_text.splitlines() if line.startswith("G1") and "region=" in line and "; travel" not in line]
    assert float(re.search(r" E([\d.]+)", t1_moves[-1]).group(1)) == pytest.approx(5, abs=1e-8)


def test_spatiotemporal_compensation_moves_boundary(tmp_path):
    src=tmp_path/"in.gcode";out=tmp_path/"out.gcode"
    src.write_text("G90\nM82\nG1 X0 Y0 Z0.2 E0 F600\nG1 X10 Y0 E10 F600\n")
    result=inject_magnetization(src,field([region()]),out,{"spatial_offset_mm":1,"temporal_offset_ms":0})
    magnetic_move=next(line for line in out.read_text().splitlines() if line.startswith("G1") and "region=T0_1" in line)
    assert float(re.search(r"X([\d.]+)",magnetic_move).group(1)) >= 6.9
    assert result.preview["compensation"]["spatial_offset_mm"]==1


@pytest.mark.parametrize(("spatial","temporal"),[(0,100),(0,-100),(1,0),(-1,0)])
def test_spatiotemporal_delta_s_and_relative_e_conservation(tmp_path,spatial,temporal):
    src=tmp_path/"relative.gcode";out=tmp_path/"out.gcode"
    src.write_text("G90\nM83\nG1 X0 Y0 Z0.2 E0 F600\nG1 X10 Y0 E10 F600\n")
    result=inject_magnetization(src,field([region()]),out,{"spatial_offset_mm":spatial,"temporal_offset_ms":temporal})
    lines=[line for line in out.read_text().splitlines() if line.startswith("G1") and re.search(r"\bE-?[\d.]+",line) and "; travel" not in line]
    values=[float(re.search(r"\bE(-?[\d.]+)",line).group(1)) for line in lines]
    assert values[-1] == pytest.approx(10, abs=1e-8)
    expected=spatial+(600/60)*(temporal/1000)
    first_mag=next(segment for layer in result.preview["layers"] for segment in layer["segments"] if segment["polarity"]==1)
    assert first_mag["start"][0] == pytest.approx(max(0,2-expected),abs=.02)


def test_mag_off_on_travel_toolchange_layer_and_end(tmp_path):
    src=tmp_path/"in.gcode";out=tmp_path/"out.gcode"
    src.write_text("G90\nM82\nG1 X0 Y0 Z0.2 E0 F600\nG1 X10 Y0 E10\nG0 X12 Y0\nT1\nG1 X15 Y0 E13\n;LAYER_CHANGE\nM2\n")
    inject_magnetization(src,field([region("T0",1,[[2,-1],[11,-1],[11,1],[2,1]]),region("T1",-1,[[12,-1],[18,-1],[18,1],[12,1]])]),out)
    text=out.read_text().splitlines()
    for idx,line in enumerate(text):
        if line.startswith("T1") or line.startswith("G0") or "LAYER_CHANGE" in line or line=="M2":
            assert "MAG_OFF" in text[max(0,idx-2):idx+1]
    assert text[-1]=="MAG_OFF" or text[-2]=="MAG_OFF"


@pytest.mark.parametrize("limits",[{"max_intensity":.4,"max_pulse_ms":150,"max_duty_cycle":.5},{"max_intensity":1,"max_pulse_ms":20,"max_duty_cycle":.5},{"max_intensity":1,"max_pulse_ms":150,"max_duty_cycle":.001}])
def test_preflight_rejects_level_pulse_or_duty(tmp_path,limits):
    src=tmp_path/"in.gcode";out=tmp_path/"out.gcode"
    src.write_text("G90\nM82\nG1 X0 Y0 Z0.2 E0 F600\nG1 X10 Y0 E10\n")
    data=field([region()]);data["safety_limits"].update(limits)
    with pytest.raises(SafetyLimitExceededError):inject_magnetization(src,data,out)


def test_preview_json_is_valid_and_contains_stats(tmp_path):
    src=tmp_path/"in.gcode";out=tmp_path/"out.gcode"
    src.write_text("G90\nM82\nG1 X0 Y0 Z0.2 E0 F600\nG1 X10 Y0 E10\n")
    result=inject_magnetization(src,field([region()]),out)
    preview=json.loads(result.preview_path.read_text())
    assert preview["layers"] and preview["statistics"]["total_layers"]>=1
    assert preview["safety_report"]["passed"]


def test_slicer_builds_required_cli_options_and_supports_t1(tmp_path,monkeypatch):
    stl0=tmp_path/"t0.stl";stl1=tmp_path/"t1.stl";out=tmp_path/"out.gcode"
    stl0.write_text("solid t0\nendsolid t0\n");stl1.write_text("solid t1\nendsolid t1\n")
    monkeypatch.setattr("ai4d.slicer.find_prusaslicer",lambda:"prusa-slicer")
    commands=[]
    def fake_run(command,**_kwargs):
        commands.extend(command);out.write_text("G90\nM82\n")
        return type("Result",(),{"returncode":0,"stdout":"","stderr":""})()
    monkeypatch.setattr("ai4d.slicer.subprocess.run",fake_run)
    monkeypatch.setattr("ai4d.slicer._slicer_capabilities",lambda _executable:frozenset({"--export-gcode","--output","--layer-height","--nozzle-diameter","--center","--no-use-relative-e-distances","--gcode-comments","--no-use-firmware-retraction","--extruder-clearance-radius","--load"}))
    slice_stl_to_gcode(stl0,stl1,SliceProfile(bed_center_xy_mm=(120,130)),out)
    assert "--no-use-relative-e-distances" in commands
    assert "--gcode-arcs=0" not in commands
    assert "--gcode-comments" in commands
    assert "--center" in commands and "--nozzle-diameter" in commands
    assert "120,130" in commands and str(stl1.resolve()) in commands


def test_slicer_missing_binary_error(monkeypatch):
    monkeypatch.setattr("ai4d.slicer.os.environ",{})
    monkeypatch.setattr("ai4d.slicer.shutil.which",lambda _name:None)
    monkeypatch.setattr("ai4d.slicer.Path.is_file",lambda _path:False)
    with pytest.raises(SlicerNotFoundError):
        from ai4d.slicer import find_prusaslicer
        find_prusaslicer()

def test_prusaslicer_command_lookup_order(monkeypatch, tmp_path):
    from ai4d.slicer import find_prusaslicer

    monkeypatch.setenv("PRUSASLICER_BIN", "custom-prusaslicer")
    monkeypatch.setattr("ai4d.slicer.shutil.which", lambda name: {"custom-prusaslicer": "/opt/custom", "prusa-slicer": "/usr/bin/prusa-slicer", "prusaslicer": "/opt/prusaslicer", "prusa-slicer-console": "/opt/console"}.get(name))
    assert find_prusaslicer() == "/opt/custom"
    monkeypatch.delenv("PRUSASLICER_BIN")
    assert find_prusaslicer() == "/usr/bin/prusa-slicer"
    monkeypatch.setattr("ai4d.slicer.shutil.which", lambda name: {"prusaslicer": "/opt/prusaslicer", "prusa-slicer-console": "/opt/console"}.get(name))
    assert find_prusaslicer() == "/opt/prusaslicer"
    monkeypatch.setattr("ai4d.slicer.shutil.which", lambda name: "/opt/console" if name == "prusa-slicer-console" else None)
    assert find_prusaslicer() == "/opt/console"


def test_arc_option_is_added_only_when_detected(monkeypatch, tmp_path):
    stl=tmp_path/"model.stl";stl.write_text("solid model\nendsolid model\n")
    out=tmp_path/"out.gcode";commands=[]
    monkeypatch.setattr("ai4d.slicer.find_prusaslicer",lambda:"slicer")
    monkeypatch.setattr("ai4d.slicer.subprocess.run",lambda command,**_kwargs:(commands.extend(command),out.write_text("G90\n"),type("Result",(),{"returncode":0,"stdout":"","stderr":""})())[2])
    common={"--export-gcode","--output","--layer-height","--nozzle-diameter","--center","--no-use-relative-e-distances","--gcode-comments","--no-use-firmware-retraction"}
    monkeypatch.setattr("ai4d.slicer._slicer_capabilities",lambda _exe:frozenset(common))
    slice_stl_to_gcode(stl,None,SliceProfile(),out)
    assert not any(arg.startswith("--gcode-arcs") or arg.startswith("--arc-fitting") for arg in commands)
    commands.clear()
    monkeypatch.setattr("ai4d.slicer._slicer_capabilities",lambda _exe:frozenset(common|{"--gcode-arcs"}))
    slice_stl_to_gcode(stl,None,SliceProfile(),out)
    assert "--gcode-arcs=0" in commands


@pytest.fixture
def api_server(tmp_path,monkeypatch):
    monkeypatch.setattr(app,"PROJECT_ROOT",tmp_path)
    monkeypatch.setattr(app,"DEVICE_CONTROL_ENABLED",False)
    server=ThreadingHTTPServer(("127.0.0.1",0),app.Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield f"http://127.0.0.1:{server.server_port}"
    finally:server.shutdown();thread.join();server.server_close()


def test_slice_inject_missing_asset_reports_not_found(api_server):
    import urllib.request
    request=urllib.request.Request(api_server+"/api/planar/slice-inject",data=json.dumps({"job_id":"missing_job"}).encode(),headers={"Content-Type":"application/json"},method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:urllib.request.urlopen(request)
    assert exc.value.code==404


def test_dispatch_is_environment_gated(api_server):
    import urllib.request
    request=urllib.request.Request(api_server+"/api/moonraker/dispatch",data=json.dumps({"job_id":"missing_job","start_print":True}).encode(),headers={"Content-Type":"application/json"},method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:urllib.request.urlopen(request)
    assert exc.value.code==403


def test_dispatch_requires_passing_safety_report(api_server,monkeypatch,tmp_path):
    import urllib.request
    monkeypatch.setattr(app,"DEVICE_CONTROL_ENABLED",True)
    asset=tmp_path/"runs"/"unsafe_job";asset.mkdir(parents=True)
    (asset/"slice_inject.json").write_text(json.dumps({"safety_report":{"passed":False}}))
    request=urllib.request.Request(api_server+"/api/moonraker/dispatch",data=json.dumps({"job_id":"unsafe_job"}).encode(),headers={"Content-Type":"application/json"},method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:urllib.request.urlopen(request)
    assert exc.value.code==400


def test_dispatch_upload_and_start_only_after_gate_passes(api_server,monkeypatch,tmp_path):
    import urllib.request
    monkeypatch.setattr(app,"DEVICE_CONTROL_ENABLED",True)
    asset=tmp_path/"runs"/"safe_job";asset.mkdir(parents=True)
    (asset/"planar_design.json").write_text(json.dumps({"semantic":{"name":"safe"}}))
    (asset/"preview_regions.json").write_text(json.dumps({"regions":[]}))
    (asset/"magnetized.gcode").write_text("G90\nM82\nMAG_OFF\n")
    import hashlib
    (asset/"slice_inject.json").write_text(json.dumps({"safety_report":{"passed":True},"gcode_sha256":hashlib.sha256((asset/"magnetized.gcode").read_bytes()).hexdigest()}))
    calls=[]
    monkeypatch.setattr(app,"_moonraker_base_url",lambda:"http://moonraker.local")
    monkeypatch.setattr(app,"_validate_http_url",lambda value,_label:value)
    class Response:
        def __enter__(self):return self
        def __exit__(self,*_args):return None
        def read(self):return b'{"result":"ok"}'
    def fake_urlopen(request,timeout):
        calls.append((request.full_url,request.data,timeout));return Response()
    import types
    monkeypatch.setattr(app,"urllib",types.SimpleNamespace(request=types.SimpleNamespace(urlopen=fake_urlopen,Request=urllib.request.Request)))
    monkeypatch.setattr(app,"_moonraker_request",lambda path,payload,timeout:(calls.append((path,payload,timeout)) or {"result":"ok"}))
    request=urllib.request.Request(api_server+"/api/moonraker/dispatch",data=json.dumps({"job_id":"safe_job","start_print":True}).encode(),headers={"Content-Type":"application/json"},method="POST")
    with urllib.request.urlopen(request) as response:result=json.loads(response.read())
    assert result["ok"] and result["uploaded"] and result["started"]
    assert calls[0][0].endswith("/server/files/upload?root=gcodes") and calls[1][0]=="/printer/print/start"


def test_slice_inject_success_is_fully_mocked(tmp_path,monkeypatch):
    import urllib.request
    monkeypatch.setattr(app,"PROJECT_ROOT",tmp_path)
    asset=tmp_path/"runs"/"slice_job";asset.mkdir(parents=True)
    (asset/"planar_design.json").write_text(json.dumps({"semantic":{"name":"test"}}))
    (asset/"preview_regions.json").write_text(json.dumps({"regions":[]}))
    (asset/"part_T0.stl").write_text("solid t0\nendsolid t0\n")
    (asset/"magnetization_field.json").write_text(json.dumps(field([region()])))
    def fake_slice(_stl0,_stl1,_profile,output):
        output.write_text("G90\nM82\nG1 X0 Y0 Z0.2 E0 F600\nG1 X10 Y0 E10\n")
    monkeypatch.setattr(app,"slice_stl_to_gcode",fake_slice)
    server=ThreadingHTTPServer(("127.0.0.1",0),app.Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        request=urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/planar/slice-inject",data=json.dumps({"job_id":"slice_job","bed_center_xy_mm":[0,0]}).encode(),headers={"Content-Type":"application/json"},method="POST")
        with urllib.request.urlopen(request) as response:result=json.loads(response.read())
    finally:server.shutdown();thread.join();server.server_close()
    assert result["ok"] and result["safety_report"]["passed"]
    assert (asset/"magnetized.gcode").is_file() and (asset/"slice_inject.json").is_file()
