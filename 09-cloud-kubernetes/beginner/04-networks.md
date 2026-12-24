# 9.4 Networks

The model service runs. On the server, `curl http://localhost:8000/` gives an answer. From your laptop, the same request gives nothing. The first idea is usually "the firewall", and sometimes that is right. But there are three other places where it can stop, and each one leaves a different trace.

Lesson 1.28 (How a request travels) followed a request through DNS, TCP and TLS. This lesson looks below that: how addresses are grouped, how a machine decides where to send a packet, and how you find the broken layer from the error message.

By the end you will be able to:

- read a block such as `10.0.1.64/26`, and say which addresses are in it
- predict which route a packet takes
- plan a DNS change so that nobody reaches the old server
- calculate what a new connection costs over a long distance
- name the failing layer from the error, before you change anything

**You need:** [lesson 9.3](03-remote-work.md) and lesson 1.28. **Time:** about 2.5 hours with the lab.

The script is [`code/network_lab.py`](../code/network_lab.py). It uses only the standard library.

## 1. Four places where a request can stop

"It works with localhost" proves one thing: the program runs. The request never left the machine. For a request from outside, four things must be right, and we test them in this order:

| Test | Question | Command |
|---|---|---|
| 1. Listening address | Does the program accept visitors from outside? | on the server: `ss -tln` |
| 2. Firewall | Is the packet let through? | the rules on the server **and** in the cloud |
| 3. Route | Is there a way there, **and a way back**? | `ip route get <address>` |
| 4. Name | Does the name lead to this server? | on the client: `getent hosts <name>` |

The order goes from the program outwards. To see whether the name matters at all, try the address instead of the name. If the address works, only the name is left.

A program does not listen on "the server". It listens on an address of the server:

| `ss -tln` shows | Who can connect |
|---|---|
| `127.0.0.1:8000` | only programs on the same machine |
| `10.0.1.77:8000` | whoever can reach that address |
| `0.0.0.0:8000` or `*:8000` | whoever can reach any address of the machine |

`127.0.0.1` is the **loopback** address: packets to it never leave the machine. Many development servers choose it on purpose, so that nobody else can reach a half-finished program. Then everybody outside is refused, and no firewall rule will change that.

The repair is to listen on `0.0.0.0`. From that moment only the firewall protects the service. For a private tool, use the SSH tunnel of lesson 9.3 instead.

## 2. Addresses and blocks

An IPv4 address is one number of 32 bits. We write it as four numbers of 8 bits, only because `10.0.1.77` is easier to read than `167772493`. (IPv6 addresses have 128 bits. The ideas below stay the same.)

Networks need to talk about many addresses at once. **CIDR** notation does this. `10.0.1.64/26` means: the first 26 bits are fixed, and the rest are free. With $32 - 26 = 6$ free bits, the block has $2^6 = 64$ addresses.

| Prefix | Free bits | Addresses |
|---|---|---|
| /32 | 0 | 1 |
| /26 | 6 | 64 |
| /24 | 8 | 256 |
| /16 | 16 | 65,536 |
| /0 | 32 | all of them |

**A longer prefix is a smaller block.** Each extra bit cuts the block in half.

**Is an address in the block?** Keep only the first 26 bits of both, and compare. For `10.0.1.64/26`, the first three numbers are fully fixed (24 bits), and two bits of the last number. We keep those two bits with the **mask** `11000000`:

| Last number | In bits | After the mask | Same as 64? |
|---|---|---|---|
| 64 | `01000000` | `01000000` | |
| 77 | `01001101` | `01000000` | yes |
| 130 | `10000010` | `10000000` | **no** |

So the block runs from 64 to 127. Address 77 is inside, and 130 is not.

### Private addresses

Three blocks are set aside for private networks ([RFC 1918](https://www.rfc-editor.org/rfc/rfc1918.html)): `10.0.0.0/8`, `172.16.0.0/12` and `192.168.0.0/16`. Nobody owns them on the internet, so every company and every home can use them inside. A server with only a private address cannot be reached from outside directly.

The second one is a common mistake. `/12` fixes the 8 bits of 172 and 4 bits of the next number. 4 bits are free there, so $2^4 = 16$ values: 172.**16** to 172.**31**. The address `172.32.0.5` is public.

**Overlaps hurt later.** Two teams both choose `10.0.0.0/16`, because all examples do. A year later their networks must be connected. Now `10.0.1.77` exists twice, and no routing table can tell them apart. Changing the addresses of a running network is slow and risky, so write down early who uses which block.

## 3. Which way does a packet go?

Every machine has a **routing table**: a list of blocks, each with a direction. For each packet, it looks for the blocks that contain the destination. If there are several, **the longest prefix wins**, because it is the most specific rule. The order in the list does not matter.

**By hand.** A machine has three routes:

| Block | Direction |
|---|---|
| `10.0.0.0/16` | local network |
| `10.0.1.64/26` | through the GPU firewall |
| `0.0.0.0/0` | internet gateway |

- `10.0.1.77` is in all three. The prefixes are 16, 26 and 0. The /26 wins: **GPU firewall**.
- `10.0.1.130` is in the /16 and the /0. The /16 wins: **local network**.
- `8.8.8.8` is only in the /0: **internet gateway**.

![77 lies inside the /26 block, 130 does not](../images/address-blocks.svg)

`0.0.0.0/0` fixes no bits, so it contains everything, and it loses against everything. That makes it the **default route**: used when nothing better exists. Whether a cloud network is "public" or "private" comes down to where this one line points (lesson [9.13](../intermediate/13-private-networks.md)).

On a Linux machine, do not calculate this in an emergency. Ask the kernel for its decision:

```bash
ip route                  # the table
ip route get 10.0.1.77    # the route it would really use
```

**The way back is a second decision.** The answer is a new packet, and the server looks into **its own** table. If the server has no route to you, the request arrives, the answer is thrown away, and you see only silence. To you it looks like a firewall.

## 4. Build it (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Routing in Python is a mask, a comparison and a maximum:

```python
def to_int(address):
    value = 0
    for part in address.split("."):
        value = (value << 8) | int(part)
    return value

def mask(length):
    return (0xFFFFFFFF << (32 - length)) & 0xFFFFFFFF

def contains(block, address):
    network, length = block.split("/")
    m = mask(int(length))
    return to_int(address) & m == to_int(network) & m

def route(address, table):
    matches = [(int(block.split("/")[1]), target)
               for block, target in table if contains(block, address)]
    return max(matches, key=lambda match: match[0])[1] if matches else None
```

`value << 8` moves the number eight bits to the left and makes room for the next part. `mask` pushes ones to the left, and the last `&` cuts off what went past 32 bits. (The script also refuses addresses that are not valid.)

If there is no match and no default route, the answer is `None`. A real machine says "Network is unreachable", and it says so at once, because nothing had to be sent.

> Run it yourself: `python code/network_lab.py route`

It decides our three addresses, and then compares `route` with Python's own `ipaddress` module on 20,000 random cases. Each case flips one bit of an address, so that it lands close to the edge of some block. That is where a wrong mask would show. If the two ever differ, the script stops with the case. Try it: remove the last `& m` in `contains`, and see whether the check notices.

## 5. Names, and answers that are out of date

Lesson 1.28 explained that every DNS answer has a **TTL**, the number of seconds for which it may be remembered. A cache is short:

```python
class DnsCache:
    def get(self, name, now):
        if name in self.answers:
            address, expires = self.answers[name]
            if now < expires:
                return address
        address, ttl = self.lookup(name)
        self.answers[name] = (address, now + ttl)
        return address
```

The time comes in as `now`, so that you can test an hour in a moment.

**Plan a move by hand.** Your service moves to a new address at 12:00. The TTL is 3,600 seconds.

- A resolver asked at 11:59 and got the old address. It may use it until **12:59**. For almost an hour, some users reach the old server and others the new one.
- So lower the TTL to 60 **before** the move. When? A resolver that asked just before the change still holds the old answer for 3,600 seconds. You must change it before **11:00**.
- Now a resolver that asked at 11:59:59 lets go at about **12:01**.

The rule: lower the TTL at least one **old** TTL before the move. Keep the old server running for a while after it, for two reasons. Some programs remember an address longer than allowed. And a client with an open connection does not ask DNS at all, until that connection closes.

**"Does not exist" is remembered too.** If you look up a new name before you create it, the resolver may keep the answer "no such name", for a time that the owner of the zone sets ([RFC 2308](https://www.rfc-editor.org/rfc/rfc2308.html)). So create first, look up afterwards.

**Two tools, two answers.** `dig` asks a DNS server. Your program first asks the system, which normally reads the file `/etc/hosts` before DNS. An old line there wins, and `dig` never shows it. `getent hosts <name>` goes the same way as most programs.

## 6. Refused, silent or unreachable

When the address is known, TCP opens a connection. The client sends a first packet (SYN), and three different things can happen. The difference is the best clue you have.

- **Refused, at once.** An answer came back: "nobody listens here". So the name, the route there and the route back all work. Check the port, the listening address, and whether the program runs. A firewall can also be set to refuse, but most are set to throw away.
- **Silence, then a timeout.** Nothing came back. A firewall threw the packet away, the machine is off, the address is wrong, or the way back is missing.
- **Unreachable.** Your own machine or a router says that there is no way to that address.

**Why does silence take so long?** The client cannot know whether the packet was lost, so it sends it again, and waits longer each time. The [tcp(7)](https://man7.org/linux/man-pages/man7/tcp.7.html) manual describes six repeats, with waits of 1, 2, 4, 8, 16, 32 and 64 seconds:

$$
1 + 2 + 4 + 8 + 16 + 32 + 64 = 127 \text{ s}
$$

Newer kernels repeat the first ones faster, and give up after 131 s by default ([kernel documentation](https://docs.kernel.org/networking/ip-sysctl.html)). Either way, a user waits more than two minutes for an answer that will not come. Always set your own limit, such as `curl --connect-timeout 5`.

## 7. TLS: which part of the certificate is wrong?

When TCP is open and TLS fails, the network is fine. The server shows a **certificate**, and the client checks three things:

| Check | Typical fault | Repair |
|---|---|---|
| **Dates** | it expired | renew it, and find out why the automatic renewal stopped |
| **Name** | it is for another name, or you used the address | use a name that the certificate lists |
| **Signer** | you made it yourself, or the server does not send the certificate in between | install the full chain, or give the client your own signer |

You can read all three without a browser:

```bash
openssl s_client -connect example.com:443 -servername example.com </dev/null \
  | openssl x509 -noout -subject -issuer -dates -ext subjectAltName
```

`subjectAltName` is the list of names that counts. `-servername` tells the server which name you want, because one address can hold the certificates of many names.

If the error speaks of a wrong version or a failed handshake instead, you are probably speaking TLS to a port that expects plain HTTP.

Turning the check off with `curl -k` is useful for one question only: is the certificate the **only** problem? It is not a repair.

## 8. What distance costs

A **round trip** is the time for a packet to go there and an answer to come back. Distance sets a lower limit for it. A faster line does not make it shorter.

**By hand.** The server is 80 ms away (round trip, an example value). The address is known already. A new connection needs:

1. one round trip for TCP,
2. one for TLS 1.3 ([RFC 8446](https://www.rfc-editor.org/rfc/rfc8446.html)),
3. one for the request and its answer.

That is $3 \times 80 = 240$ ms, even if the model needs no time at all. On a connection that is already open, only the third one is left: **80 ms**.

Now a script sends 100 requests, one after the other:

- a new connection each time: $100 \times 240 = 24{,}000$ ms
- one connection for all: $240 + 99 \times 80 = 8{,}160$ ms

Reuse saves two thirds. In Python this is the difference between calling `requests.get` in a loop and keeping one `requests.Session`. If that is still too slow, send many rows in one request, or move the caller closer to the server. A faster GPU cannot repair a distance.

## 9. Lab: break every layer

We build a small network inside one Linux machine. A **network namespace** is a separate copy of the network part of the kernel, with its own addresses, routes and firewall rules ([ip-netns(8)](https://man7.org/linux/man-pages/man8/ip-netns.8.html)). Containers use the same thing (lesson [9.5](05-container-from-scratch.md)). You can break everything here and never lock yourself out.

> **What this can cost:** nothing on your own computer. A rented machine bills until you delete it.

Copy `network_lab.py` to the machine `lab` from lesson 9.2, as before. Inside it, build a client and a server with a router between them:

```bash
sudo apt install -y iptables
for n in client router server; do sudo ip netns add $n; sudo ip -n $n link set lo up; done
sudo ip link add c0 netns client type veth peer name r0 netns router
sudo ip link add s0 netns server type veth peer name r1 netns router
sudo ip -n client addr add 10.0.2.10/24 dev c0
sudo ip -n router addr add 10.0.2.1/24 dev r0
sudo ip -n router addr add 10.0.1.65/26 dev r1
sudo ip -n server addr add 10.0.1.77/26 dev s0
sudo ip -n client link set c0 up; sudo ip -n router link set r0 up
sudo ip -n router link set r1 up; sudo ip -n server link set s0 up
sudo ip -n client route add default via 10.0.2.1
sudo ip -n server route add default via 10.0.1.65
sudo ip netns exec router sysctl -w net.ipv4.ip_forward=1
sudo mkdir -p /etc/netns/client
echo "10.0.1.77 model.internal" | sudo tee /etc/netns/client/hosts
```

The last file is the `hosts` file of the client only. Two short names save typing. Then start the service:

```bash
C() { sudo ip netns exec client "$@"; }
S() { sudo ip netns exec server "$@"; }
S python3 -m http.server 8000 --bind 0.0.0.0 </dev/null >/dev/null 2>&1 &
```

> Run it yourself: `C python3 network_lab.py probe model.internal 8000`

`probe` tries name, connection and TLS in order, and says which one failed. It should report `OPEN`. If not, repair the network first, with `C ip route get 10.0.1.77` and `S ss -tln`.

Now break one thing at a time. **Write down your prediction, probe, then undo it.**

| | Break | Undo |
|---|---|---|
| 1 | `sudo pkill -f '[h]ttp.server'`, then start it with `--bind 127.0.0.1` | start it again with `0.0.0.0` |
| 2 | `S iptables -A INPUT -p tcp --dport 8000 -j DROP` | the same with `-D` instead of `-A` |
| 3 | `S iptables -A INPUT -p tcp --dport 8000 -j REJECT` | the same with `-D` |
| 4 | `C ip route del default` | `C ip route add default via 10.0.2.1` |
| 5 | `S ip route del default` | `S ip route add default via 10.0.1.65` |
| 6 | probe the name `modle.internal` | |
| 7 | probe `model.internal 8000 --tls` | |

What you should see, and why:

- **1 and 3 both say refused.** The error alone cannot separate them. `S ss -tln` can.
- **2 and 5 are both silent.** Again the client cannot separate them. Run `S curl http://10.0.1.77:8000/` on the server itself. In case 5 it works, because this request needs no way back through the router. In case 2 it hangs as well, because our rule covers every visitor.
- **4 fails at once** with a route error. Nothing was sent.
- **6** fails at the name (this client has no DNS server to ask), and **7** at the handshake, because the server speaks plain HTTP.

If one of your results differs, first check that the earlier break is undone. Two faults at the same time are the usual reason.

**A certificate of your own.** Make one for `model.internal`, and serve it:

```bash
openssl req -x509 -newkey rsa:2048 -noenc -days 2 -keyout key.pem -out cert.pem \
  -subj /CN=model.internal -addext "subjectAltName=DNS:model.internal"
S openssl s_server -accept 8443 -cert cert.pem -key key.pem -www </dev/null >/dev/null 2>&1 &
C curl https://model.internal:8443/
C curl --cacert cert.pem https://model.internal:8443/
C curl --cacert cert.pem https://10.0.1.77:8443/
```

The first should fail at the signer, which nobody knows. The second accepts our signer and should work. The third reaches the same server with the same certificate, and should fail at the name. For all of these, curl's exit code is 60, so read the message and not only the code.

**Delete everything:**

```bash
sudo pkill -f '[h]ttp.server'; sudo pkill -f '[s]_server'
for n in client router server; do sudo ip netns delete $n; done
sudo rm -r /etc/netns/client; rm key.pem cert.pem
ip netns list
```

The last command must print nothing. Then leave the machine, run `multipass delete lab`, and check with `multipass list`.

## 10. Where this picture breaks

**There can be several firewalls.** The server has one, the cloud has another one outside it, and your office may block ports on the way out. An open rule in one does not help against the others.

**`ping` is a weak test.** It uses another protocol (ICMP) than your service. A firewall may block ping and let port 443 through, or the reverse. Test the port you need.

**Something may stand in between.** With a load balancer or a proxy, the client's connection ends there, and a second one goes to your server. Then a 502 or 503 can come from the proxy, although your program never saw the request. Test both halves.

**The place matters.** Test from the machine that has the problem, not from your laptop.

## Exercises

**1. By hand.** How many addresses are in `10.0.4.0/22`, and what is the last one?

**2. By hand.** The routes are `10.0.0.0/8` to A, `10.0.0.0/20` to B, `10.0.8.0/22` to C and `0.0.0.0/0` to D. Where do 10.0.9.1, 10.0.12.5, 10.0.16.1 and 11.0.0.1 go?

**3. By hand.** The TTL is 14,400 seconds, and you move at 18:00. When must you lower it, at the latest?

**4. By hand.** A caller is 120 ms away and sends 20 requests one after the other. Compare new connections (TCP and TLS 1.3) with one connection.

**5. Diagnose.** Name the layer and your first test. (a) Works with the address, not with the name. (b) Refused from outside, fine with localhost. (c) Timeout from the office, fine from home. (d) `curl` says that the certificate has expired.

**6. Code (optional, section 4).** Write `block_range(block)`, which returns the first and last address of a block as numbers, with `to_int` and `mask`.

<details>
<summary>Answers</summary>

**1.** $2^{10} = 1{,}024$. The third number has two free bits, so it runs from 4 to 7. The last address is 10.0.7.255.

**2.** `10.0.0.0/20` covers 10.0.0.0 to 10.0.15.255, and `10.0.8.0/22` covers 10.0.8.0 to 10.0.11.255. So: 10.0.9.1 to C, 10.0.12.5 to B, 10.0.16.1 to A, 11.0.0.1 to D.

**3.** 14,400 s are 4 hours, so before 14:00.

**4.** New: $20 \times 3 \times 120 = 7{,}200$ ms. One: $360 + 19 \times 120 = 2{,}640$ ms.

**5.** (a) The name: `getent hosts` and then `dig`. (b) The listening address: `ss -tln`. (c) A firewall, probably one that allows only some source addresses, or one in the office. Compare the rules with your address. (d) TLS. The network works. Read the dates with `openssl`.

**6.**

```python
def block_range(block):
    network, length = block.split("/")
    first = to_int(network) & mask(int(length))
    return first, first + 2 ** (32 - int(length)) - 1
```
</details>

## Check yourself

<details>
<summary>Why is "connection refused" better news than a timeout?</summary>

An answer came back. So the address is in use, and both directions work. Only the last step is wrong.
</details>

<details>
<summary>A packet matches a /16 and a /24. Which route is used?</summary>

The /24. The longer prefix is more specific. The order in the table does not matter.
</details>

<details>
<summary>You opened the port in the cloud firewall and still get "refused". What now?</summary>

Look at the listening address with `ss -tln`. If it says `127.0.0.1`, no firewall rule can help.
</details>

## Summary

- Test in order: listening address, firewall, route, name. The program must listen on an address that visitors can reach.
- `/26` means 26 fixed bits and 64 addresses. The longest matching prefix wins.
- The way back is its own decision, on the other machine.
- Refused means that somebody answered. Silence means a drop, a wrong address or no way back.
- Lower the TTL one old TTL before a move.
- A new connection costs round trips. Reuse it.

**Next: [9.5 A Container from Linux Parts](05-container-from-scratch.md).** You have used a network namespace. Together with a few other parts of the kernel, it makes a container.

## Further reading

- [RFC 4632](https://www.rfc-editor.org/rfc/rfc4632.html). CIDR, and why the longest match is needed.
- [ip-route(8)](https://man7.org/linux/man-pages/man8/ip-route.8.html).
- [curl and certificates](https://curl.se/docs/sslcerts.html). What to do instead of `-k`.
- Ilya Grigorik, [*High Performance Browser Networking*](https://hpbn.co/). Free online.

The linked pages were checked on 23 December 2026.
