# Compute ledger

26 December 2026, UTC. Use bound environment credentials only. AWS SDK variables referring to an unavailable named profile were unset in the subprocess. First AWS request was CloudWatch PutMetricAlarm in us-east-1 for psy-llm-cost-450-20261226-0721. Billing EstimatedCharges, maximum over six hours, USD 450. Confirmed project=psy-llm tag. No external notification address configured. State initially INSUFFICIENT_DATA. This is account-wide, delayed, and may not receive metrics. Enforce the project limit independently.

- Inventory following alarm creation. EC2 DescribeRegions and DescribeInstances in pending, running and stopping states returned zero across all 17 enabled regions. AWS instance spend $0. Reserve up to $0.10 per month for this alarm if outside free allowance.
- Service Quotas GetServiceQuota in us-east-1 returned 8 vCPUs for on-demand G and VT and 8 for spot G and VT. Pricing GetProducts, Linux shared tenancy in Northern Virginia, on-demand g6e.2xlarge $2.24208 per hour, g6.2xlarge $0.9776, g5.2xlarge $1.212. EC2 DescribeImages found the Amazon Deep Learning images. Recheck prices if resuming substantially later.
- Stop before projected project spend reaches $450 including storage, IPv4, monitoring and data transfer. Cap each job in advance. Tag all created resources project=psy-llm, use instance-initiated termination with a time limit and check inventory when done. Only clean up our own recorded IDs.

No GPU launched as of this entry.
