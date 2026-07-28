import numpy as np
from gnuradio import gr
import time
import pmt

class usrp_freq_sweeper(gr.sync_block):
    def __init__(self, start_freq=1e9, stop_freq=2e9, step_freq=10e6, dwell_time=0.5):
        gr.sync_block.__init__(
            self,
            name='USRP Frequency Sweeper',
            in_sig=None,
            out_sig=None
        )
        # Validate parameters
        if step_freq == 0:
            raise ValueError("step_freq cannot be zero!")
        if dwell_time <= 0:
            raise ValueError("dwell_time must be positive!")
        
        self.start_freq = float(start_freq)
        self.stop_freq = float(stop_freq)
        self.step_freq = float(step_freq)
        self.dwell_time = float(dwell_time)
        self.current_freq = self.start_freq
        self.last_update = time.time()
        
        # Register output message port
        self.message_port_register_out(pmt.intern("freq_cmd"))
        
        # Debug output (ASCII-safe)
        print(f"[Sweeper] Initialized: {self.start_freq/1e6} MHz to {self.stop_freq/1e6} MHz, Step: {self.step_freq/1e6} MHz, Dwell: {self.dwell_time*1000} ms")

    def work(self, input_items, output_items):
        now = time.time()
        elapsed = now - self.last_update
        if elapsed >= self.dwell_time:
            try:
                # Update frequency
                self.current_freq += self.step_freq
                if (self.step_freq > 0 and self.current_freq > self.stop_freq) or \
                   (self.step_freq < 0 and self.current_freq < self.stop_freq):
                    self.current_freq = self.start_freq
                
                # Send frequency command to USRP
                cmd = pmt.dict_add(
                    pmt.make_dict(),
                    pmt.intern("freq"),
                    pmt.from_double(float(self.current_freq))
                )  # <-- Fixed: Added closing parenthesis
                cmd = pmt.dict_add(cmd, pmt.intern("chan"), pmt.from_long(0))  # Replaced from_uint64 with from_long
                self.message_port_pub(pmt.intern("freq_cmd"), cmd)
                
                print(f"[Sweeper] Freq: {self.current_freq/1e6:.2f} MHz")  # Debug
                self.last_update = now
                
            except Exception as e:
                print(f"[ERROR] Sweeper update failed: {str(e)}")
                
        return 0