import pathlib

def test_user_content_rendered_escaped():
    src = pathlib.Path('views/home.py').read_text(encoding='utf-8')
    # Must not render raw message content as markdown/HTML
    assert 'st.markdown(m[\"content\"])' not in src
    assert 'st.markdown(str(m.get(\"content\") or \"\").replace(\"<\", \"&lt;\").replace(\">\", \"&gt;\"))' in src

def test_deploy_space_user_content_rendered_escaped():
    src = pathlib.Path('deploy/space/views/home.py').read_text(encoding='utf-8')
    assert 'st.markdown(m[\"content\"])' not in src
    assert 'st.markdown(str(m.get(\"content\") or \"\").replace(\"<\", \"&lt;\").replace(\">\", \"&gt;\"))' in src
