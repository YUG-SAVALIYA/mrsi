from validate_backtester import run_full
import json

def strip_metadata(r):
    r_copy = json.loads(json.dumps(r))
    r_copy.pop("execution_time_ms", None)
    if "metrics" in r_copy and "actual_traded" in r_copy["metrics"]:
        r_copy["metrics"]["actual_traded"].pop("execution_time_ms", None)
    return r_copy

def main():
    r1 = strip_metadata(run_full())
    r2 = strip_metadata(run_full())
    
    r1_str = json.dumps(r1, sort_keys=True)
    r2_str = json.dumps(r2, sort_keys=True)
    
    if r1_str == r2_str:
        print("Runs are identical")
    else:
        for k in r1.keys():
            if json.dumps(r1[k], sort_keys=True) != json.dumps(r2[k], sort_keys=True):
                print(f"Difference in key: {k}")
                # check subkeys
                if isinstance(r1[k], dict):
                    for sk in r1[k].keys():
                        if json.dumps(r1[k][sk], sort_keys=True) != json.dumps(r2[k][sk], sort_keys=True):
                            print(f"  Difference in subkey: {sk}")
                            print(f"  R1: {r1[k][sk]}")
                            print(f"  R2: {r2[k][sk]}")

if __name__ == "__main__":
    main()
