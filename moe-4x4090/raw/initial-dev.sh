set -u
p=/root/miniconda3/envs/vllm-dev/bin/python
while ! test -f logs/06-realroutes.rc;do sleep 2;done
test "$(cat logs/06-realroutes.rc)" = 0 || exit 2
"$p" build_layouts.py routes01 || exit 3
for item in A Bdiag C D B;do
 tag="dev01-$item";cfg=$item;client=dev.sh
 if [[ $item == Bdiag ]];then export EP_OBS_PATH="$PWD/eplb-observation";cfg=B;client=bdiag.sh;else unset EP_OBS_PATH;fi
 "$p" serve_batch.py "$tag" "$cfg" "$client" > "logs/trial-$tag.log" 2>&1
 rc=$?;echo "$rc" >"logs/trial-$tag.rc"
 if [[ $rc == 0 && $item != A && $item != Bdiag ]];then "$p" check_accuracy.py dev01-A "$tag" >> "logs/trial-$tag.log" 2>&1;fi
done

