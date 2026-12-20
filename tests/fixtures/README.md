# 테스트용 파일

- `travel.pdf`: 2쪽짜리 한글 PDF (1쪽 국내 출장, 2쪽 해외 출장). python-docx로 만든 DOCX를
  LibreOffice로 PDF로 바꿨다 (`soffice --headless --convert-to pdf`). 한글이 글자 층으로
  들어간 PDF는 테스트 안에서 만들기 어려워(글꼴을 심어야 한다) 파일로 둔다
- `handbook.pdf`: 3쪽짜리 한글 PDF. 쪽마다 머리글("사내 규정집 · 인사총무팀")과 쪽 번호가 든
  바닥글("대외비 - 1 -")이 있다. A6 종이에 python-docx로 머리글·바닥글(PAGE 필드)을 넣은 DOCX를
  LibreOffice로 바꿨다. 낱말 사이 공백을 글자 대신 위치로 그려서 pypdf로 뽑으면 띄어쓰기가 빠진다
