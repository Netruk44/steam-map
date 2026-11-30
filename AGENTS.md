## Writing Readme Text
When it's necessary to create a new README file for new content, always begin
it with a clear notice for the reader:

> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

If a README contains this notice, you may freely make edits to its contents.

However, if a README lacks an AI-written notice, and it appears to be human-
edited, then you should **not** directly edit its visible contents. Instead,
offer suggestions, revisions and replacements as <!--markdown comments--> in
the file. You may freely add, edit and remove text which is inside of a
comment.

Avoid adding comments for every new change implemented as a result of a user
request. Only things which affects users of the repository or are decisions a
user might need to make should be documented. Changes which can be hidden from
the user as an implementation detail don't need to be called out in a readme
once its implemented.