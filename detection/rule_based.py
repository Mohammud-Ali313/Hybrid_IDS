
from collections import defaultdict
import time

# Store activity of each IP
ip_activity = defaultdict(list)

def detect_port_scan(src_ip, dst_port):
    current_time = time.time()

    ip_activity[src_ip].append((current_time, dst_port))

    # Keep activity from the last 10 seconds
    ip_activity[src_ip] = [
        item for item in ip_activity[src_ip]
        if current_time - item[0] <= 10
    ]

    # Count different destination ports
    unique_ports = set(
        item[1] for item in ip_activity[src_ip]
    )

    if len(unique_ports) >= 20:
        return "Port Scan Detected"

    return None


def detect_syn_flood(src_ip, packet_flags):
    current_time = time.time()

    if packet_flags == "S":
        ip_activity[src_ip].append(
            (current_time, "SYN")
        )

        syn_count = sum(
            1 for item in ip_activity[src_ip]
            if item[1] == "SYN"
            and current_time - item[0] <= 5
        )

        if syn_count >= 50:
            return "Possible SYN Flood"

    return None


def check_rules(src_ip, dst_port, packet_flags):
    alerts = []

    port_alert = detect_port_scan(src_ip, dst_port)

    if port_alert:
        alerts.append(port_alert)

    syn_alert = detect_syn_flood(src_ip, packet_flags)

    if syn_alert:
        alerts.append(syn_alert)

    return alerts
