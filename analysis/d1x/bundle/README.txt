D1X 번들 — 다른 계정에서 D1XALL·D1XREST 계산의 한 몫을 돌리기

전체 전이상태 195,862개(D1XALL 94,454 + D1XREST 101,408)를 block 52개로 나누어 계정 6개가 나눠 맡는다(parts.csv).
몫 0은 원래 계정(yeseo1ee, UBAI)이 맡고, 1~5는 이 번들을 쓰는 계정이 맡는다. 몫마다 약 31,000 core-h이다.
방법은 원래 계정과 같다: 같은 프로그램, 같은 환경(autodE 1.4.5, GFN2-xTB, ORCA 6.1.1), 같은 목록과 판정.
바뀐 것은 폴더 위치뿐이다(install.sh가 경로를 이 폴더로 옮긴다).

1. 옮기기
   d1xb.zip을 계정의 디스크로 옮긴다. 계산 노드에서 보이는 곳이어야 하고, 여유가 60 GB 이상 있어야 한다.
   설치에 약 30 GB를 쓰고, 계산 중에는 block 몇 개가 잠깐 풀려 몇 GB를 더 쓴다.

2. 풀기
   unzip d1xb.zip          (d1xb/ 폴더가 생긴다. 풀고 나면 zip은 지워도 된다)

3. 제출 (계정마다 다른 번호)
   cd d1xb && sbatch start.slurm <몫 번호 1~5>
   - 설치(약 30분~1시간), 두 계산의 큐 준비, 감시 일꾼 제출이 이어진다.
   - 감시 일꾼이 일꾼 9개를 내고 자기도 계산한다. 그래서 10개가 동시에 돈다.
   - 일꾼은 42시간이 지나면 새 일을 맡지 않고, 끝나기 전에 다음 일꾼을 낸다.
   - 모두 한꺼번에 끝나도 감시 일꾼의 다음 잡(afterany dependency)이 시작하면서 10개를 다시 채운다.
   - 반응 하나가 8시간을 넘으면 실패로 두고 다음으로 넘어간다(원래 계정과 같은 규칙 W-1).
   - 한 묶음에서 오류가 20 %를 넘은 노드는 12시간 동안 쓰지 않는다. 12시간 안에 노드 4개가 그러면 멈춘다(STOP).
   - 설치 기록: d1xb/d1xb_start_<잡 번호>.out. 끝에 "START OK"가 있어야 한다.

4. 보기
   cat d1xb/tmp/d1x/tfa/progress.txt d1xb/tmp/d1x/tfr/progress.txt
   squeue -u $USER
   멈춘 까닭: cat d1xb/tmp/d1x/tfa/ctl/STOP d1xb/tmp/d1x/tfr/ctl/STOP

5. 끝나면 (저절로 된다)
   계산이 모두 끝나면 감시 일꾼의 다음 잡(afterany)이 결과를 한 파일로 묶는다.
     d1xb/tmp/d1x/d1xb_part<번호>_results.tar.gz         (약 1 GB: 이 몫의 block, 큐, 기록, forms_all, tokens_all)
     d1xb/tmp/d1x/d1xb_part<번호>_results.tar.gz.sha256
   두 파일을 원래 계정으로 옮긴다(예: /gpfs/tmp_cpu2/yeseo1ee/d1xb/in/). 그 계정에서 이렇게 합친다.
     cd /gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x
     sbatch -p cpu1,cpu2 analysis/d1x/bundle/merge.slurm /gpfs/tmp_cpu2/yeseo1ee/d1xb/in/d1xb_part<번호>_results.tar.gz
   마지막 몫이 합쳐지면 그 잡이 두 계산의 final(forms_all, tokens_all)을 여섯 몫 전부로 다시 만든다.
   합치기가 끝나면 그 계정의 d1xb/ 폴더는 지워도 된다: chmod -R u+w d1xb && rm -rf d1xb

조절
   일꾼 줄이기·늘리기   echo 4 > d1xb/tmp/d1x/tfa/ctl/W_RUN   (tfr/ctl/W_RUN도 같다. 기본 9, 감시 일꾼까지 10)
   모두 멈추기          touch d1xb/tmp/d1x/tfa/ctl/HOLD d1xb/tmp/d1x/tfr/ctl/HOLD   (맡은 chunk까지만 하고 끝난다)
   다시 시작하기        HOLD(또는 원인을 고친 뒤 STOP)를 지우고 다시 cd d1xb && sbatch start.slurm <같은 번호>
                       설치는 건너뛰고, 나쁜 노드 표시를 비운 뒤 감시 일꾼만 다시 낸다.
                       STOP이나 HOLD가 남아 있으면 시작하지 않고 그 내용을 기록에 적는다.

주의
   - 몫 번호는 계정마다 달라야 한다. 두 계정이 같은 번호로 돌면 같은 계산을 두 번 한다.
   - 이 번들의 ORCA 6.1.1은 원래 계정의 학술 라이선스로 받은 것이다. 이 번들을 쓰는 계정도 같은 라이선스 범위여야 한다.
   - 파티션은 cpu1,cpu2, 일꾼 하나는 24코어·96 GB·48시간이다(원래 계정과 같다).
   - 이 계산은 잡을 보통 11개, 두 계산이 바뀔 때는 20개까지 쓴다(제출 한도 20). 그 계정의 다른 잡이 많으면 일꾼이 줄어든다.
