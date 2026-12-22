"""Runs the plugin in VapourSynth: finds and removes a scratch, same result with every instruction set and field flag, 8 to 16 bit.

usage: test_descratch.py [PLUGIN_FILE]   (without a file the installed, autoloaded plugin is used)
"""
import sys

import vapoursynth as vs

core = vs.core
if len(sys.argv) > 1:
    core.std.LoadPlugin(sys.argv[1])


def planes(clip):
    frame = clip.get_frame(0)
    return [bytes(frame[p]) for p in range(frame.format.num_planes)]


base = core.std.BlankClip(width=704, height=480, format=vs.YUV420P8, color=[120, 128, 128], length=1)
dark = core.std.BlankClip(base, width=2, color=[90, 110, 110])
light = core.std.BlankClip(base, width=2, color=[150, 150, 150])
parts = [core.std.CropAbs(base, 200, 480), dark, core.std.CropAbs(base, 300, 480), light, core.std.CropAbs(base, 200, 480)]
clip = core.std.StackHorizontal(parts)
args = dict(modey=3, modeu=3, modev=3, maxwidth=3)
reference = planes(core.descratch.DeScratch(clip, opt=0, **args))
assert planes(clip)[0] != reference[0] == planes(base)[0], 'the luma scratches were not removed'

tested = []
for opt in range(-1, 5):
    try:
        out = core.descratch.DeScratch(clip, opt=opt, **args)
    except vs.Error as e:
        assert opt > 0 and 'not supported by this CPU' in str(e), e
        continue
    assert planes(out) == reference, f'opt={opt} differs from C'
    tested.append(opt)
assert len(tested) > 2, 'no vector code tested'

# with this blurlen the height of the shrunken picture is not divisible by 4
expected = planes(core.descratch.DeScratch(clip, blurlen=30, **args))
for field in (1, 2):
    out = core.descratch.DeScratch(core.std.SetFieldBased(clip, field), blurlen=30, **args)
    assert planes(out) == expected, f'_FieldBased={field} differs'
    assert out.get_frame(0).props['_FieldBased'] == field, 'the field flag got lost'

for bits in (9, 10, 12, 14, 16):
    for ssw, ssh in ((1, 1), (1, 0), (0, 0)):
        fmt = core.query_video_format(vs.YUV, vs.INTEGER, bits, ssw, ssh)
        deep, deep_base = core.resize.Point(clip, format=fmt), core.resize.Point(base, format=fmt)
        expected = planes(core.descratch.DeScratch(deep, opt=0, **args))
        assert planes(deep)[0] != expected[0] == planes(deep_base)[0], f'{fmt.name}: the luma scratches were not removed'
        for opt in tested:
            assert planes(core.descratch.DeScratch(deep, opt=opt, **args)) == expected, f'{fmt.name}: opt={opt} differs from C'

for fmt in (vs.YUV444PS, vs.RGB24, vs.GRAY8, vs.YUV410P8):
    try:
        core.descratch.DeScratch(core.std.BlankClip(format=fmt))
    except vs.Error as e:
        assert 'Video must be' in str(e), e
    else:
        raise AssertionError(f'format {int(fmt)} was accepted')
print('ok, opt', tested)
