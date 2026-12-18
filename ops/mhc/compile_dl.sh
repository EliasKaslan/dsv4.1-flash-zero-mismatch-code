#!/bin/bash
set -e
source "${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export PATH=/usr/local/python3.12.16/bin:$PATH
export Q_KERNEL_DIR="${Q_KERNEL_DIR:?absolute path to the parent kernel metadata}"
cd "${DL_SRC:?absolute path to the patched device project}"
mkdir -p kernel
id=MhcPreSinkhornPremix_cec22182078a8eaf7af3cb2e65094e45
for x in '' _relocatable;do
 flag=()
 if [[ -n "$x" ]];then flag+=(--op_relocatable_kernel_binary=true);fi
 asc_opc "$PWD/src/mhc_pre_sinkhorn_premix_apt/MhcPreSinkhornPremix.py" --main_func=mhc_pre_sinkhorn_premix --input_param="$PWD/gen/${id}${x}_param.json" --soc_version=Ascend950PR_9599 --output="$PWD/kernel" --impl_mode=high_performance,optional --simplified_key_mode=0 --op_mode=dynamic "${flag[@]}"
done
python3 - <<'PY'
import json,pathlib,hashlib,os
for p in pathlib.Path('kernel').glob('MhcPreSinkhornPremix_*.json'):
 a=json.loads(p.read_bytes());b=json.loads((pathlib.Path(os.environ['Q_KERNEL_DIR'])/p.name).read_bytes())
 assert a['sha256']==hashlib.sha256(p.with_suffix('.o').read_bytes()).hexdigest()
 a['filePath']=b['filePath']
 assert all(a[k]==b[k] for k in set(a)|set(b) if k!='sha256')
 p.write_text(json.dumps(a,indent=2))
assert len(list(pathlib.Path('kernel').glob('MhcPreSinkhornPremix_*.json')))==2
print('BUILD VERIFIED')
PY

