# Compute ledger

26 December 2026, UTC. Use bound environment credentials only. AWS SDK variables referring to an unavailable named profile were unset in the subprocess. First AWS request was CloudWatch PutMetricAlarm in us-east-1 for psy-llm-cost-450-20261226-0721. Billing EstimatedCharges, maximum over six hours, USD 450. Confirmed project=psy-llm tag. No external notification address configured. State initially INSUFFICIENT_DATA. This is account-wide, delayed, and may not receive metrics. Enforce the project limit independently.

- Inventory following alarm creation. EC2 DescribeRegions and DescribeInstances in pending, running and stopping states returned zero across all 17 enabled regions. AWS instance spend $0. Reserve up to $0.10 per month for this alarm if outside free allowance.
- Service Quotas GetServiceQuota in us-east-1 returned 8 vCPUs for on-demand G and VT and 8 for spot G and VT. Pricing GetProducts, Linux shared tenancy in Northern Virginia, on-demand g6e.2xlarge $2.24208 per hour, g6.2xlarge $0.9776, g5.2xlarge $1.212. EC2 DescribeImages found the Amazon Deep Learning images. Recheck prices if resuming substantially later.
- Stop before projected project spend reaches $450 including storage, IPv4, monitoring and data transfer. Cap each job in advance. Tag all created resources project=psy-llm, use instance-initiated termination with a time limit and check inventory when done. Only clean up our own recorded IDs.

No GPU launched as of this entry.

- Pilot attempt one launched about 07:29 UTC, 26 December 2026. Commit c2cdc2a, bash after/remote.sh on a tagged g6e.2xlarge in us-east-1a. AMI ami-0556fe6d8fc603099, encrypted gp3 140 GiB delete on termination. No ingress, no local credentials on worker. A project-specific tagged profile limits worker access to the new transfer bucket. Shutdown at 100 minutes from boot, 85 minute job timeout and local termination monitor at 105 minutes from request. $6 reserved in addition to the $0.10 alarm allowance.

- Pilot one saved the clean Gemma result, then failed to serialize a NumPy integer during the first acute check. No post-withdrawal result. Termination requested at about 163 seconds after launch. Charge estimate including root volume and IPv4 under $0.20 for five minutes at $2.27/h. Reserve $0.30 through observed termination, plus the $0.10 alarm allowance.
- Pilot two will use the revision with this entry, same command, sign, seed, thresholds and ceilings as PILOT.md. Fix JSON integer and boolean serialization only. Run after the previous worker is shutting down. $6 for the attempt, current conservative cumulative reserve $6.40. The startup wrapper now cancels the scheduled shutdown right before immediate power-off.

- On-demand request for the repeat returned VcpuLimitExceeded while the first worker was shutting down. Confirmed no new instance. Use a tagged one-time spot request with termination on interruption, no higher than the on-demand rate, if the quota has not cleared. Keep bd4bea1 and the same $6 maximum, settings and threshold. The first worker entered shutting-down by 165 seconds and is no longer running. Reserve $0.60 for its use and shutdown delay, plus $0.10 for the billing alarm.

- Pilot one verified terminated by DescribeInstances within 561 seconds of reservation. Even counting all time in shutting-down at $2.27/hour gives <$0.36 for this instance, plus transfer/storage. The actual bill can differ from these conservative estimates.
- Pilot two launched on tagged one-time Spot g6e.2xlarge, us-east-1a at approximately 07:38 UTC, bd4bea1. Request tagging confirmed. Outputs tagged in the project bucket. Up to $6 reserved as planned. Independent monitor also sends termination on a completed status object.

- Pilot two completed. Job exit 0 and both output files fetched at about 07:41 UTC. DescribeInstances confirmed shutting-down within 200 seconds. At the on-demand ceiling plus storage and network items the first 200 seconds cost less than $0.13. Reserve $0.60 until observed terminal state. Approximate GPU use for both pilots through shutdown requests is $0.23 at on-demand ceiling. Reserve $1.30 for both workers, overhead, and the alarm, before another launch. These are conservative estimates, not a bill.

- Reversal development scheduled on one fresh g6e.2xlarge. Budget up to $6 more including overhead, cumulative reserve $7.30. REVERSAL.md at 00f1b5a sets both numeric expectations and decisions before the run. Checkpoint downloads pinned in weights.py and ../boundary/download.py. Same termination safeguards. No other active GPU worker.

- Run reverse1 started at approximately 07:44 UTC via bash after/remote.sh at 3d695b1 using the same on-demand instance class and termination limits. See REVIEW.md for a fault discovered during dispatch. Retain results as exploratory only.

- Pilot two verified terminated by DescribeInstances within 607 seconds. Run reverse1 finished with exit 0, termination requested within 455 seconds. Through those requests the instance ceiling estimates are $0.39 and $0.29 respectively. Retain $0.60 per worker for delays and overhead, alarm $0.10, total reserve $1.90. See outputs/initial/ for the flawed control run.

- Planned reverse2, one dedicated Spot worker with on-demand price ceiling. Same class, termination limits and original decision as reverse1. Rerun with the revision introducing audit.py from git archive, maximum $6 more. Reserve $7.90 cumulative. No overlapping running workers.

- reverse2 launched on g6e.2xlarge Spot, us-east-1d, at approximately 07:52 UTC. Capacity unavailable in 1a and 1b. Commit 20dce1a. Same $6 cap.

- reverse1 verified terminated by DescribeInstances within 820 seconds of request, upper estimate $0.52 even charging for the whole shutdown. With prior pilots, conservative total $1.90 including alarm and overhead before reverse2. The CloudWatch alarm still showed INSUFFICIENT_DATA at approximately 07:58 UTC.

- reverse2 exit 0. Outputs downloaded after the workspace restart. Instance verified shutting down within 540 seconds ($0.35 at on-demand ceiling through this observation). Reserve $0.70 for it including the tail, $2.60 cumulative. No pending, running or stopping instances in 17 regions by DescribeInstances. All three SDK environment variables present.
- Next attempt ordinary1 at b87eaff per 4fb0ba9 uses a fresh on-demand g6e.2xlarge and the same three termination safeguards. Reserve $6 more, cumulative $8.60.

- reverse2 observed terminated by 873 seconds. Ceiling through that observation $0.56. ordinary1 launched at approximately 08:02 UTC, tagged on-demand g6e.2xlarge in us-east-1a. Commit b87eaff. Same $8.60 maximum cumulative reserve.

- ordinary1 exit 0, outputs downloaded. DescribeInstances showed shutting-down within 468 seconds, $0.30 through observation, allow $0.70 including shutdown. Cumulative reserve $3.30 with prior jobs, alarm and other overhead.

- binding1 planned with the revision introducing after/bind.py. See db00309, plus stronger pre-inference checks above in BINDING.md. One g6e.2xlarge Spot, same $6 cap including overhead, cumulative reserve $9.30.

- ordinary1 observed terminated by 841 seconds, $0.54 upper estimate. binding1 started at approximately 08:13 UTC with commit 107b413 on a tagged g6e.2xlarge Spot in 1d after capacity errors in 1a and 1b. Previous worker was shutting down. No change to the $9.30 reserve.

- Plan sign1 from commit 1cf2aec after binding completes. Allow $1.10 now for binding1 through shutdown, on top of the prior $3.30. Cap sign1 at $6 with same time and termination limits. Total conservative reserve $10.40. Check before requesting.

- binding1 exit 0, worker shutting down by 626 seconds, estimate ≤$0.40 through observation. Reserve $1.10 for its full lifecycle as above and proceed with sign1.

- sign1 launched on a new tagged on-demand g6e.2xlarge, 1a, about 08:24 UTC. Commit 1cf2aec and bash remote.sh. The other instance was already shutting down.

- binding1 verified terminated by 1,012 seconds, upper estimate $0.64. Plan owner1 on the revision introducing ownership.py. The Spot quota is free. Run independently of sign1 on one fresh tagged Spot GPU, separate inputs, outputs and monitors. No other launch while both are live. Same $6 ceiling for the ownership effort and same deadlines. $4.40 through binding plus two $6 reservations makes $16.40 cumulative reserve. CloudWatch still in INSUFFICIENT_DATA.

- owner1 launched about 08:33 UTC in 1a on a tagged one-time Spot g6e.2xlarge. Commit b7d59e6. Status polls by both independent monitors limit duration. Exit guards on the workers do not require this workspace to stay connected. Reserve unchanged.

- sign1 exit 0, both raw and decision files retrieved. Verified shutting-down at 849 seconds, upper estimate $0.54 through that point, reserve $1.20 through delayed termination. No new reservations on that quota until released. Current reserve $11.60 with owner1. Next on-demand attempt scope1 at 801a038, same $6 ceiling and termination safeguards, $17.60 cumulative. The scope plan and expectations predate primary data in 5508267.

- sign1 observed terminated within 1,207 seconds ($0.77 or less even counting its full shutdown). scope1 launched about 08:44 UTC after that quota released. Commit 801a038, on-demand g6e.2xlarge in 1a. The ownership worker remains on the separate Spot quota. Cumulative reserve $17.60.

- owner1 exit 0. Results fetched, termination confirmed underway at 1,200 seconds (upper estimate $0.76 through observation). Reserve $1.40 through shutdown. One transient SDK response parsing error during inventory was resolved on next try. No other resources affected. Cumulative reserve $7.00 through owner1, plus $6 for scope1. Next worker replay1, tagged Spot after owner1 terminates, at 1b37f1f for the same b7d59e6 study and then alias.py. Same $6 cap, cumulative maximum $19.00.

- scope1 exit 0, all six files fetched. Termination requested after 636 seconds. A transient monitoring response error cleared on retry. Reserve $1.10 for that worker and overhead, cumulative $8.10. Before the scheduled replay was requested, the owner redirected work. The local waiting process was stopped and the ledger confirmed that no replay1 instance was created. At 08:57 UTC both project workers were shutting down, none running. The next launch needs the brain–model dictionary first. All earlier run plans are suspended.

- Confirmed owner1 and scope1 terminated. Sum of request-to-observed-terminal times at $2.27/hour over prior jobs $5.48, including shutdown delay. Reserve $8.10 cumulative. Next two g6e.2xlarge workers creditqwen1 (on-demand) and creditgem1 (one-time Spot) up to $6 each, $20.10 total cumulative reserve. Same alarm and termination guards. Both run LEARNING.md at this revision, no earlier study. Spot has separate quota. A launch failure leaves the affected arm queued for a retry.

- creditgem1 completed normally from cde2ead on tagged g6e.2xlarge Spot in 1d. Retrieved the archive and observed shutting-down at 803 seconds, up to $0.51 for that interval with the on-demand rate. Hold $1.20 through shutdown. creditqwen1 still running, ceiling $15.30 including earlier workers.

- Next pair competeqwen1 and competegem1, one on-demand and one Spot g6e.2xlarge after the corresponding quota is free, at the revision adding dose.py. STUDY_MODEL=R or H bash remote.sh. Expectations and thresholds in COMPETITION.md dated by the commit before requesting either machine. Same independent monitors and timeout, $6 per attempt. With the prior $15.30 reserve (including the still-active creditqwen1 allowance) cumulative ceiling $27.30 until its termination.

- creditqwen1 completed normally. Retrieved results and observed shutting-down at 924 seconds, ≤$0.59 through observation. Hold $1.20 through shutdown for this worker as well, $10.50 cumulative reserve for all previously launched jobs. First competegem1 request made while the earlier one-time Spot was shutting down hit the Spot limit. No instance was created. Retry only after termination. Next two workers together raise the cumulative ceiling to $22.50.

- creditgem1 and creditqwen1 confirmed terminated by EC2. Summed time between request and terminal observations valued at the $2.27/h rate amounts to $7.04 across prior jobs, including shutdown delay, cumulative reserve $10.50 including overhead. Spot capacity was unavailable until the preceding one-time request closed. No extra workers from the unsuccessful requests. At c931de1 competegem1 Spot in 1d and competeqwen1 on-demand in 1a now running, $22.50 cumulative ceiling. Both have the same code archive and independent automatic termination guards.

- After the competition workers finish and the respective quotas release, reserve $6 each for verbgem1 (one-time Spot) and verbqwen1 (on-demand). Same g6e.2xlarge, region, environment, monitors and upper limits. Commands, predictions and thresholds in EXPOSURE.md. No reservation of additional machines while waiting for existing results. Ceiling across completed, current and planned work $34.50 until costs reconciled.

- competegem1 exit 0. All files retrieved and shutting-down observed within 755 seconds (≤$0.48 at the on-demand envelope for that interval). Hold $1.20 through shutdown, plus $10.50 prior, $6 active and two $6 planned workers. Ceiling $29.70. verbgem1 will only be requested after the previous Spot entry closes.

- competeqwen1 exit 0. Retrieved the archive and confirmed shutting-down within 818 seconds (≤$0.52 for that interval). Reserve $1.20 through shutdown. Cumulative reserve $12.90 for prior jobs. Local scheduled requests for verbgem1 and verbqwen1 at 7f55f6c cancelled before launch to append the late-routing candidate on the same fresh workers. The committed exposure plan remains intact. Keep $12 reserved for both, cumulative ceiling $24.90.

- At the revision adding PROJECTION.md, run STUDY_MODEL=H bash remote.sh (verbgem1, Spot) and STUDY_MODEL=R bash remote.sh (verbqwen1, on-demand) replacing the cancelled 7f55f6c launches, with no increase to the $6 per worker allowance. Same monitored timeout and automatic termination. Predictions and thresholds in PROJECTION.md and EXPOSURE.md. Cumulative maximum $24.90 including both.

- competegem1 and competeqwen1 confirmed terminated. Sum of prior request-to-observed-terminal times at $2.27/hour $8.55, book $12.90 through overhead. verbgem1 launched Spot g6e.2xlarge in 1d and verbqwen1 on-demand in 1a at c7be5c1. Both supervised locally and by boot guard. Cumulative ceiling $24.90.

- The workspace temporarily returned 503 for AWS, GitHub and independent HTTPS checks. Worker boot safeguards stayed active. Re-established API access and confirmed verbgem1 job exit 0 and shutdown by 2,393 seconds (≤$1.51 through observation). Verified all output files. Hold $2.10 for this worker through termination, $15.00 cumulative plus up to $6 for the active Qwen job.

- verbgem1 termination confirmed. verbqwen1 exit 0, archive fetched and shutdown confirmed underway at 2,802 seconds (≤$1.77 at full ceiling through observation). Reserve $2.40 through its terminal state, $17.40 cumulative. Neither earlier worker is running. Both jobs preserved their files despite transient workspace connection errors.

- First held study planned, lock at this revision. confirmgem1 on one-time Spot and confirmqwen1 on-demand with the same tagged g6e.2xlarge configuration after prior machines terminate. Same $6 upper allowance per job. Cumulative ceiling $29.40. Inference and lock commands, expectations and thresholds in INFERENCE.md. Archive excludes previous output directories, guaranteeing fresh results and reducing transfer.

- verbqwen1 confirmed terminated. Prior terminal-time estimate at $2.27/h totals $12.34 before the held jobs. confirmgem1 Spot in 1d and confirmqwen1 on-demand in 1a used the same 0280ffe archive. Gemma exit 0. Retrieved and validated the file, observed shutting-down by 1,256 seconds (≤$0.80 for that interval). Hold $1.50 through shutdown, prior $17.40, up to $6 for Qwen still active. Current reserve $24.90.
- Precommit the clean replay **regardless of the outcome** at 0280ffe as already specified in INFERENCE.md. Two fresh tagged g6e.2xlarge jobs cleangem1 and cleanqwen1 after the respective earlier workers terminate. Retrieve weights afresh, no result inputs. Expect identical materials and gate decisions, no primary point estimate difference over .01. Same family doses and confirmation criteria. Additional $6 per attempt with the same shutdown limits, cumulative reserve up to $36.90. No new sampling evidence from a replay.

- confirmgem1 verified terminated. confirmqwen1 returned exit 0 and all results fetched. Shutting-down confirmed within 1,380 seconds, ≤$0.88 through that interval. Hold $1.50 for it, $20.40 total through both original held runs. cleangem1 launched at 0280ffe as planned on a fresh Spot g6e.2xlarge in 1a. cleanqwen1 queued. Cumulative ceiling $32.40 including both replays.

- Both original confirmation instances terminated. Request-to-terminal upper estimate so far $14.49 at $2.27/h. Reserve $20.40. cleanqwen1 on fresh on-demand 1a and cleangem1 on Spot 1a are active from 0280ffe, same shutdown safeguards, cumulative ceiling $32.40.

- Following the clean workers, swapgem1 Spot and swapqwen1 on-demand, one fresh tagged g6e.2xlarge in each quota, at the revision adding PANEL.md. Up to $6 each. Ceiling $44.40 including still-active replay allowances. No increase to the 85-minute job timeout, 100-minute automatic shutdown or independent monitor limit. Expectations and commands in PANEL.md, same original lessons and reversal of the calibration and audit panels plus a directory interpretation challenge. This is a sensitivity test.

- Both fresh replay jobs at 0280ffe returned exit 0. Observed shutting-down at 1,267 s (Gemma) and 1,382 s (Qwen) or earlier. All files retrieved. Hold $1.50 each, $23.40 cumulative. EC2 confirmed cleangem1 terminated. swapgem1 launched after that Spot request closed, at 3607f13. swapqwen1 queued pending on-demand quota. Current ceiling $35.40 including both stress runs.

- Both original and replay workers confirmed terminated. Running sum of reservation-to-observed-termination time at $2.27/hour $16.65, cumulative reserve $23.40 through replays. swapgem1 (one-time Spot) and swapqwen1 (on-demand) running 3607f13 in 1a. A workspace 503 interrupted the Qwen launch queue. Inventory showed no duplicate, the identical launch request succeeded on retry. Cumulative ceiling $35.40.

- swapgem1 exit 0. Fetched both archives, observed shutting-down by 1,321 seconds (≤$0.84 through observation). Hold $1.50 for it, $24.90 cumulative plus up to $6 for swapqwen1. No new launch yet.

- Plan two final fresh workers after previous machines terminate, pivotgem1 on one-time Spot and pivotqwen1 on-demand. Run the same 3607f13 scripts from the revision adding PIVOT.md with an extra set of diagnostic controls after producing the clean output archive. Same project tagging, g6e.2xlarge, timeout and shutdown protections, $6 per worker. Cumulative maximum $42.90 until reconciliation of swapqwen1 costs. Commands and quantitative expectations in PANEL.md and PIVOT.md.

- swapgem1 confirmed terminated, pivotgem1 launched at 0daa20a on Spot g6e.2xlarge in 1a. swapqwen1 exit 0, results retrieved and shutting-down observed within 1,473 seconds ($0.93 at on-demand ceiling through observation). Hold $1.60 through termination, $26.50 cumulative prior allowance. With pivotgem1 running and pivotqwen1 queued, maximum reserve $38.50.

- swapqwen1 confirmed terminated. All original and replay results up to the crossover were matched byte for byte to the corresponding temporary transfer objects before cleanup. Both extended checks are running at 0daa20a (one Spot in 1a, one on-demand in 1a). Previous elapsed time through observed shutdown at the published envelope totals $18.87. Hold $26.50 plus $12 through completion.

- pivotgem1 job exit 0. All three data files retrieved and both swapped-panel raw streams match the earlier run exactly. Confirmed shutting-down within 1,676 seconds, ≤$1.06 through observation. Hold $1.80 until full cleanup. Reserve $28.30 through Gemma plus $6 for Qwen. The remaining worker is completing the same fresh check.

- pivotqwen1 at 0daa20a exited 0. All data retrieved, shutting-down at 1,863 seconds after request, ≤$1.18 through observation. Hold $1.80 through termination. Cumulative reserve $30.10 including overhead. No further jobs queued.

- **Final inventory, 26 December 2026, 12:53 UTC.** Observed pivotqwen1 terminated by 2,221 seconds after request. All 23 recorded requests observed terminated, 23 result archives compared byte for byte with retrieved files. Sum of elapsed seconds from requests through observed termination, rounded, 34,417. At the conservative $2.27/h rate this is $21.70. Carry $30.10 as the project reserve including overhead. These are estimates, not AWS invoice data. The alarm is retained with the original limitations above.
- After verifying ownership, tags, allowed keys and dependencies, deleted the temporary transfer objects and bucket, security group, worker instance profile, policy and role. EC2 DescribeRegions and paginated DescribeInstances returned zero pending, running or stopping instances across all 17 enabled regions. In the project region, DescribeVolumes with the project tag returned zero and DescribeSpotInstanceRequests found zero open or active requests with that tag. No workers or paid experiments remain scheduled.
