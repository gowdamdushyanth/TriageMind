"""The cited lines of a network flow in plain words, for the model that checks Gemini's claims (27 Dec 2026).

A line such as "dpkts: 0" says little to a model that was trained on sentences. The same fact as a sentence is
"The destination sent 0 packets back (dpkts: 0)." Every value is copied, nothing is added beyond the meaning of the field in the UNSW-NB15
documentation. A line that is not known here stays as it is. The analyst and Gemini still see the original lines.
"""

from __future__ import annotations

from typing import Iterable

from src.pipeline.flow_context import SERVICE_DEFINITIONS, STATE_DEFINITIONS

SENTENCES = {
    "Predicted attack category": "An automatic classifier, a machine-learning model, flagged this network flow and predicts the attack category {v}.",
    "Attack probability": "The classifier reports an attack probability of {v}.",
    "dur": "The flow lasted {v} seconds.",
    "proto": "The flow uses the protocol {v}.",
    "spkts": "The source sent {v} packets to the destination.",
    "dpkts": "The destination sent {v} packets back to the source.",
    "sbytes": "The source sent {v} bytes to the destination.",
    "dbytes": "The destination sent {v} bytes back to the source.",
    "rate": "The flow has a rate of {v} packets per second.",
    "sttl": "The source time to live (TTL) is {v}.",
    "dttl": "The destination time to live (TTL) is {v}.",
    "sload": "The source sent {v} bits per second (source load).",
    "dload": "The destination sent {v} bits per second (destination load).",
    "sloss": "{v} source packets were retransmitted or lost.",
    "dloss": "{v} destination packets were retransmitted or lost.",
    "sinpkt": "The mean time between source packets is {v} milliseconds.",
    "dinpkt": "The mean time between destination packets is {v} milliseconds.",
    "sjit": "The source jitter is {v} milliseconds.",
    "djit": "The destination jitter is {v} milliseconds.",
    "swin": "The source TCP window size is {v}.",
    "stcpb": "The source TCP base sequence number is {v}.",
    "dtcpb": "The destination TCP base sequence number is {v}.",
    "dwin": "The destination TCP window size is {v}.",
    "tcprtt": "The TCP connection set-up round-trip time is {v} seconds.",
    "synack": "The time between the SYN and the SYN-ACK packets is {v} seconds.",
    "ackdat": "The time between the SYN-ACK and the ACK packets is {v} seconds.",
    "smean": "The mean size of the packets sent by the source is {v} bytes.",
    "dmean": "The mean size of the packets sent by the destination is {v} bytes.",
    "trans_depth": "The depth of the HTTP request and response transaction is {v}.",
    "response_body_len": "The web server returned {v} bytes of content (response body length).",
    "ct_srv_src": "{v} of the last 100 connections had the same service and source address.",
    "ct_state_ttl": "The count for this state and range of time-to-live values is {v}.",
    "ct_dst_ltm": "{v} of the last 100 connections had the same destination address.",
    "ct_src_dport_ltm": "{v} of the last 100 connections had the same source address and destination port.",
    "ct_dst_sport_ltm": "{v} of the last 100 connections had the same destination address and source port.",
    "ct_dst_src_ltm": "{v} of the last 100 connections had the same source and destination address.",
    "is_ftp_login": "The value for an FTP login with user name and password is {v} (1 means yes, 0 means no).",
    "ct_ftp_cmd": "{v} FTP sessions contained a command.",
    "ct_flw_http_mthd": "{v} HTTP methods, such as GET and POST, were seen in the flow.",
    "ct_src_ltm": "{v} of the last 100 connections had the same source address.",
    "ct_srv_dst": "{v} of the last 100 connections had the same service and destination address.",
    "is_sm_ips_ports": "The value for equal source and destination addresses and ports is {v} (1 means yes, 0 means no).",
}
SOURCE = "Source: UNSW-NB15-compatible network-flow record"


def plain_line(line: str) -> str:
    line = str(line).strip()
    if line == SOURCE:
        return "This is the record of one network flow, compatible with the UNSW-NB15 dataset."
    name, found, value = line.partition(": ")
    if not found:
        return line
    if name == "service":
        meaning = SERVICE_DEFINITIONS.get(value)
        text = "No standard service was identified for the flow." if value == "-" else f"The flow uses the service {value}." + (f" {meaning}" if meaning else "")
    elif name == "state":
        text = f"The connection state is {value}." + (f" {STATE_DEFINITIONS[value]}" if value in STATE_DEFINITIONS else "")
    elif name in SENTENCES:
        text = SENTENCES[name].format(v=value)
    else:
        return line
    return f"{text} ({line})"


def plain_evidence(lines: Iterable[str]) -> str:
    return " ".join(plain_line(line) for line in lines)
