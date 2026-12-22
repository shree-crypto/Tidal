# SPDX-License-Identifier: AGPL-3.0-only
"""Run the Tidal tests on AWS (plan approved by the user on Dec 21: Linux + Windows c6id.2xlarge,
about US$3.90 before tax, cap US$20). Uses the AWS keys in the environment; never prints them.

  python3 launch.py check      # read-only: who am I, AMIs, default VPC
  python3 launch.py launch     # bucket + uploads + both instances (terminate themselves when done)
  python3 launch.py status     # instance states and which result files exist
  python3 launch.py collect    # download results to ./aws-results
  python3 launch.py cleanup    # terminate anything still tagged tidal-test, delete the bucket
No inbound ports, no IAM roles: instances fetch inputs and return results with presigned S3 URLs.
"""
import boto3, json, os, sys, secrets, zipfile, time, pathlib

REGION = "us-east-1"
ITYPE = "c6id.2xlarge"
HERE = pathlib.Path(__file__).resolve().parent
ENGINE = HERE.parent
STATE = HERE / "state.json"
TAG = {"Key": "project", "Value": "tidal-test"}
ses = boto3.session.Session(region_name=REGION)
ec2, s3, ssm = ses.client("ec2"), ses.client("s3"), ses.client("ssm")

def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}

def save(st):
    STATE.write_text(json.dumps(st, indent=1))

def ami(param):
    return ssm.get_parameter(Name=param)["Parameter"]["Value"]

def check():
    ident = ses.client("sts").get_caller_identity()
    print("account ends", ident["Account"][-4:])
    print("linux ami", ami("/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"))
    print("windows ami", ami("/aws/service/ami-windows-latest/Windows_Server-2022-English-Full-Base"))
    vpcs = ec2.describe_vpcs(Filters=[{"Name": "isDefault", "Values": ["true"]}])["Vpcs"]
    print("default vpc", bool(vpcs))
    off = ec2.describe_instance_type_offerings(Filters=[{"Name": "instance-type", "Values": [ITYPE]}])["InstanceTypeOfferings"]
    print(ITYPE, "offered in", REGION, bool(off))

def url(method, key, hours=12):
    st = state()
    return s3.generate_presigned_url(method, Params={"Bucket": st["bucket"], "Key": key}, ExpiresIn=hours * 3600)

def launch():
    st = state()
    if st.get("instances"):
        sys.exit("already launched; run status/collect/cleanup")
    st["bucket"] = "tidal-test-" + secrets.token_hex(6)
    s3.create_bucket(Bucket=st["bucket"])
    s3.put_public_access_block(Bucket=st["bucket"], PublicAccessBlockConfiguration={k: True for k in ["BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets"]})
    save(st)
    s3.upload_file(str(ENGINE / "dist/tidal-linux-x86_64"), st["bucket"], "in/tidal")
    kz = HERE / "kit.zip"
    with zipfile.ZipFile(kz, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["tidal.exe", "tidal-laptop.ps1", "wt2_sample.txt"]:
            z.write(ENGINE / "laptop" / f, f)
    s3.upload_file(str(kz), st["bucket"], "in/kit.zip")
    lin = (HERE / "linux-userdata.sh").read_text().replace("__BIN_URL__", url("get_object", "in/tidal")) \
        .replace("__PUT_LOG__", url("put_object", "out/linux-log.txt")).replace("__PUT_RES__", url("put_object", "out/linux-results.tgz"))
    win = (HERE / "windows-userdata.ps1").read_text().replace("__KIT_URL__", url("get_object", "in/kit.zip")) \
        .replace("__PUT_LOG__", url("put_object", "out/windows-log.txt")).replace("__PUT_RES__", url("put_object", "out/windows-results.zip"))
    common = dict(InstanceType=ITYPE, MinCount=1, MaxCount=1, InstanceInitiatedShutdownBehavior="terminate",
                  MetadataOptions={"HttpTokens": "required"})
    st["instances"] = {}
    r = ec2.run_instances(ImageId=ami("/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"), UserData=lin,
                          BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 30, "VolumeType": "gp3", "DeleteOnTermination": True}}],
                          TagSpecifications=[{"ResourceType": "instance", "Tags": [TAG, {"Key": "Name", "Value": "tidal-linux"}]}], **common)
    st["instances"]["linux"] = r["Instances"][0]["InstanceId"]
    save(st)
    r = ec2.run_instances(ImageId=ami("/aws/service/ami-windows-latest/Windows_Server-2022-English-Full-Base"), UserData=win,
                          BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 50, "VolumeType": "gp3", "DeleteOnTermination": True}}],
                          TagSpecifications=[{"ResourceType": "instance", "Tags": [TAG, {"Key": "Name", "Value": "tidal-windows"}]}], **common)
    st["instances"]["windows"] = r["Instances"][0]["InstanceId"]
    st["launched"] = time.time()
    save(st)
    print("launched", st["instances"])

def status():
    st = state()
    ids = list(st.get("instances", {}).values())
    if ids:
        for res in ec2.describe_instances(InstanceIds=ids)["Reservations"]:
            for i in res["Instances"]:
                print(i["InstanceId"], [t["Value"] for t in i.get("Tags", []) if t["Key"] == "Name"], i["State"]["Name"], i.get("LaunchTime"))
    if st.get("bucket"):
        objs = s3.list_objects_v2(Bucket=st["bucket"], Prefix="out/").get("Contents", [])
        print("results:", [(o["Key"], o["Size"]) for o in objs])
    if st.get("launched"):
        print("hours since launch %.2f" % ((time.time() - st["launched"]) / 3600))

def collect():
    st = state()
    out = HERE / "aws-results"
    out.mkdir(exist_ok=True)
    for o in s3.list_objects_v2(Bucket=st["bucket"], Prefix="out/").get("Contents", []):
        s3.download_file(st["bucket"], o["Key"], str(out / o["Key"].split("/")[-1]))
        print("got", o["Key"])

def cleanup():
    st = state()
    ids = list(st.get("instances", {}).values())
    live = []
    if ids:
        for res in ec2.describe_instances(InstanceIds=ids)["Reservations"]:
            live += [i["InstanceId"] for i in res["Instances"] if i["State"]["Name"] not in ("terminated", "shutting-down")]
    if live:
        ec2.terminate_instances(InstanceIds=live)
        print("terminated", live)
    if st.get("bucket"):
        for o in s3.list_objects_v2(Bucket=st["bucket"]).get("Contents", []):
            s3.delete_object(Bucket=st["bucket"], Key=o["Key"])
        s3.delete_bucket(Bucket=st["bucket"])
        print("deleted bucket")
    st["cleaned"] = True
    save(st)

if __name__ == "__main__":
    {"check": check, "launch": launch, "status": status, "collect": collect, "cleanup": cleanup}[sys.argv[1]]()
