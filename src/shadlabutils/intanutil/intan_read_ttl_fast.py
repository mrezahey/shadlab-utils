"""Fast, low-memory reader for the timestamps (t) and digital inputs
(board_dig_in_raw) of an Intan RHS file.

Instead of reading every data block one at a time and filling arrays for
every signal type, this maps the file into memory (nothing is loaded yet)
and copies out only the 4-byte timestamp and the 2-byte digital-input word
of each sample. Memory used is about 6 bytes per sample.
"""

import numpy as np

from shadlabutils.intanutil.data import get_bytes_per_data_block


def _dig_in_offset(header, samples_per_block):
    """Byte offset of the digital-input section inside one data block.

    RHS block layout, in order:
      timestamps        4 bytes  x 1 channel
      amplifier         2 bytes  x num_amplifier_channels
      dc amplifier      2 bytes  x num_amplifier_channels (only if saved)
      stim              2 bytes  x num_amplifier_channels
      board ADC         2 bytes  x num_board_adc_channels
      board DAC         2 bytes  x num_board_dac_channels
      digital in        2 bytes  x 1 (if any dig-in channel is enabled)
      digital out       2 bytes  x 1 (if any dig-out channel is enabled)
    """
    n_amp = header['num_amplifier_channels']
    n_amp_sections = 3 if header['dc_amplifier_data_saved'] else 2
    n_uint16_channels = (n_amp * n_amp_sections
                         + header['num_board_adc_channels']
                         + header['num_board_dac_channels'])
    return samples_per_block * (4 + 2 * n_uint16_channels)


def read_all_data_blocks(header, num_samples, num_blocks, fid):
    """Reads only the timestamps and board_dig_in_raw from the file.

    Same call as before; returns a dict with, each of length num_samples:
      't': int32 timestamps in samples (divide by header['sample_rate']
           for seconds), the same raw values the original reader gives
      'board_dig_in_raw': uint16; each bit is one digital input channel,
           so (data['board_dig_in_raw'] >> 1) & 1 gives DIGITAL-IN-02, etc.
    Leaves fid at the end of the data, so check_end_of_file still works.
    """
    if header['num_board_dig_in_channels'] < 1:
        raise ValueError('No digital input channels were saved in this file.')

    samples_per_block = header['num_samples_per_data_block']
    bytes_per_block = get_bytes_per_data_block(header)
    offset = _dig_in_offset(header, samples_per_block)
    data_start = fid.tell()

    # Map the data section as a (blocks x bytes) grid. This loads nothing.
    blocks = np.memmap(fid, dtype=np.uint8, mode='r', offset=data_start,
                       shape=(num_blocks, bytes_per_block))

    # Timestamps are the first 4 bytes x samples_per_block of every block,
    # stored as little-endian signed 32-bit integers (sample numbers).
    t_bytes = np.array(blocks[:, :4 * samples_per_block])
    t = t_bytes.view('<i4').reshape(-1)[:num_samples]

    # Copy out just the digital-input bytes of every block, then view them
    # as little-endian 16-bit words.
    dig_bytes = np.array(blocks[:, offset:offset + 2 * samples_per_block])
    dig_in_raw = dig_bytes.view('<u2').reshape(-1)[:num_samples]
    del blocks

    fid.seek(data_start + num_blocks * bytes_per_block)
    return {'t': t, 'board_dig_in_raw': dig_in_raw}
